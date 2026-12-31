import os
import shutil
import sqlite3
import ssl
import subprocess
import sys
import threading
from contextlib import closing

import pytest

import clusterAnalysisModule as cam
import dataSourceHandler as dsh

MINUTE = 60_000
DAY = 24 * 60 * MINUTE
STEP = {"1d": DAY, "1h": 60 * MINUTE, "15m": 15 * MINUTE}
PER_DAY = {"1d": 1, "1h": 24, "15m": 96}
INTERVALS = ["1d", "1h", "15m"]
OLD_COLUMNS = "open,high,low,close,volume,tradeCount,takerVolume"

TODAY = 20_000 * DAY
# 10:20 UTC: the 10:00 1h candle, the 10:15 15m candle and today's 1d candle are still open
NOW = TODAY + 10 * 60 * MINUTE + 20 * MINUTE


class FakeResponse:
    def __init__(self, payload, status=200, headers=None):
        self.payload = payload
        self.status_code = status
        self.headers = headers or {}

    def json(self):
        return self.payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise dsh.req.HTTPError(f"status {self.status_code}", response=self)


class FakeBinance:
    """Serves klines with Binance semantics: inclusive bounds, limit, open candle included."""

    def __init__(self, now):
        self.now = now
        self.urls = []
        self.sessions = []
        self.timeouts = []
        self.missing = set()
        self.fail_interval = None
        self.settling = 0  # ms after the end of a candle, until then some of its trades are missing
        self.faults = {}  # by request number, 1 is the server time: what is returned or raised instead of the answer

    def get(self, url, params=None, **kwargs):
        self.urls.append(url)
        fault = self.faults.get(len(self.urls))
        if isinstance(fault, Exception):
            raise fault
        if fault:
            return fault
        if url.endswith("/time"):
            return FakeResponse({"serverTime": self.now})
        interval = params["interval"]
        if interval == self.fail_interval:
            return FakeResponse({"code": -1003, "msg": "Too many requests"}, 429)
        step = STEP[interval]
        end = min(params.get("endTime", self.now), self.now)
        first = -(-params["startTime"] // step) * step
        price = "2.0" if "fapi" in url else "1.0"
        rows = []
        for t in range(first, end + 1, step):
            if (interval, t) in self.missing:
                continue
            volume = "10" if self.now >= t + step + self.settling else "9"
            rows.append([t, price, price, price, price, volume, t + step - 1, "0", 5, "4", "0", "0"])
            if len(rows) == params["limit"]:
                break
        return FakeResponse(rows)


@pytest.fixture
def binance(monkeypatch):
    for interval in INTERVALS:
        for market in "sf":
            dsh.cursor.execute(f"DROP TABLE IF EXISTS rawData_{interval}_{market}")
            dsh.cursor.execute(f"CREATE TABLE rawData_{interval}_{market}({OLD_COLUMNS},openTime INTEGER PRIMARY KEY)")
            dsh.cursor.execute(f"UPDATE rawData_{interval}_meta_{market} "
                               "SET lastUpdateDate='01-12-2025', lastEndTime=0, rawDataCount=0")
    dsh.dataBase.commit()
    fake = FakeBinance(NOW)
    def request(session, method, url, params=None, **kwargs):
        fake.sessions.append(session)
        fake.timeouts.append(kwargs.get("timeout"))
        return fake.get(url, params=params)

    monkeypatch.setattr(dsh.req.Session, "request", request)
    return fake


def open_times(interval, market="s"):
    return [row[-1] for row in dsh.GetDataArray_SQL_AllCols(f"rawData_{interval}_{market}")]


def expected_times(interval, days, now=NOW):
    step = STEP[interval]
    return list(range((now // DAY - days) * DAY, now - step + 1, step))


@pytest.fixture
def folders(tmp_path):
    """A copy of the program, so that the real database is never used, and the folder it is started from."""
    program, elsewhere = tmp_path / "program", tmp_path / "elsewhere"
    program.mkdir()
    elsewhere.mkdir()
    shutil.copy(dsh.__file__, program)
    return program, elsewhere


def run_script(path, program, cwd):
    path.write_text("import dataSourceHandler")
    env = dict(os.environ, PYTHONPATH=str(program))
    subprocess.run([sys.executable, path], cwd=cwd, env=env, check=True, capture_output=True)


def test_program_started_from_another_folder_uses_its_own_database(folders):
    program, elsewhere = folders
    run_script(program / "program.py", program, elsewhere)
    assert os.listdir(program / "SQLite") == ["market.db"]
    assert os.listdir(elsewhere) == []


def test_script_of_another_folder_uses_the_current_one(folders):
    # the tests and the trials depend on it to stay away from the real database
    program, elsewhere = folders
    run_script(elsewhere / "trial.py", program, elsewhere)
    assert os.listdir(elsewhere / "SQLite") == ["market.db"]
    assert not (program / "SQLite").exists()


def test_programs_without_a_window_do_not_need_tkinter(tmp_path):
    # some installations of Python do not have it
    code = "import sys; sys.modules['tkinter'] = None; import backtestModule, clusterAnalysisModule, forwardTestModule, NeuralNetModule"
    env = dict(os.environ, PYTHONPATH=os.path.dirname(dsh.__file__))
    subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env, check=True, capture_output=True)


def test_startup_creates_raw_tables_with_unique_open_time_last(tmp_path):
    # Also covers a fresh clone, where the SQLite folder does not exist
    code = "import dataSourceHandler"
    env = dict(os.environ, PYTHONPATH=os.path.dirname(dsh.__file__))
    subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env, check=True, capture_output=True)
    assert os.listdir(tmp_path / "SQLite") == ["market.db"]
    db = sqlite3.connect(tmp_path / "SQLite" / "market.db")
    columns = {table: len(db.execute(f"PRAGMA table_info({table})").fetchall())
               for (table,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    assert columns == {
        **{f"rawData_{i}_{m}": 8 for i in INTERVALS for m in "sf"},
        **{f"rawData_{i}_meta_{m}": 4 for i in INTERVALS for m in "sf"},
        "proc_Ord0_Data_1d_s": 16, "proc_Ord0_Data_1h_s": 10, "proc_Ord0_Data_15m_s": 8,
        "proc_Ord0_Data_1d_f": 14, "proc_Ord0_Data_1h_f": 8, "proc_Ord0_Data_15m_f": 6,
        **{f"proc_Ord1_Data_{i}_s": 7 for i in INTERVALS},
        **{f"secondOrderDelta_{i}_s": 4 for i in INTERVALS},
        **{f"operatorAnalysis_{i}_s": 3 for i in INTERVALS},
        "nestedVertexComputation_1h_15min_s": 3,
        "persistenceDistance_1d": 8, "persistenceDistance_1w": 8, "meta_PDD_1d": 2, "meta_PDD_1w": 2,
    }
    for interval in INTERVALS:
        for market in "sf":
            table = f"rawData_{interval}_{market}"
            assert db.execute(f"PRAGMA table_info({table})").fetchall()[-1][1] == "openTime"
            insert = f"INSERT INTO {table} VALUES (1,1,1,1,1,1,1,?)"
            db.execute(insert, (DAY,))
            with pytest.raises(sqlite3.IntegrityError):
                db.execute(insert, (DAY,))
    db.close()


def test_damaged_database_is_named_at_the_start_and_kept(tmp_path):
    (tmp_path / "SQLite").mkdir()
    path = tmp_path / "SQLite" / "market.db"
    path.write_bytes(b"not a database " * 100)
    env = dict(os.environ, PYTHONPATH=os.path.dirname(dsh.__file__))
    start = subprocess.run([sys.executable, "-c", "import dataSourceHandler"], cwd=tmp_path, env=env, capture_output=True, text=True)
    last_line = start.stderr.strip().splitlines()[-1]
    assert "market.db is damaged" in last_line and "move it to another folder and import the candles again" in last_line
    assert path.read_bytes() == b"not a database " * 100


def damage(path, table):  # one page of the file is lost, as in a bad disk, and the others are right
    with closing(sqlite3.connect(path)) as db:
        page, = db.execute("SELECT rootpage FROM sqlite_master WHERE name = ?", (table,)).fetchone()
        size, = db.execute("PRAGMA page_size").fetchone()
    with open(path, "r+b") as file:
        file.seek((page - 1) * size)
        file.write(bytes(size))


@pytest.fixture
def damaged(tmp_path, monkeypatch):  # a database that still opens
    (tmp_path / "SQLite").mkdir()
    monkeypatch.setattr(dsh, "baseAdress", str(tmp_path))
    dsh.startupSQLiteDataSources()
    path = tmp_path / "SQLite" / "market.db"
    damage(path, "rawData_15m_s")
    damage(path, "meta_PDD_1d")
    with closing(sqlite3.connect(path)) as db:
        monkeypatch.setattr(dsh, "dataBase", db)
        monkeypatch.setattr(dsh, "cursor", db.cursor())
        yield


@pytest.mark.parametrize("use", [
    lambda: dsh.GetRawDataSummary("15m", True),  # the window does it before it opens
    lambda: dsh.StoredBounds("rawData_15m_s"),
    lambda: dsh.GetDataArray_SQL("rawData_15m_s", "openTime"),
    lambda: dsh.GetDataArray_SQL_AllCols("rawData_15m_s"),
    lambda: dsh.AddData2DArray_SQL("rawData_15m_s", candles(1)),
    lambda: dsh.DeleteLibrary_SQL("rawData_15m_s"),
    lambda: dsh.StoreRawData({"15m": candles(1)}, True, True),
    lambda: dsh.SetPersistenceMeta_SQL("1d", "01-01-2026", 0),
    lambda: cam.CheckData("15m"),
], ids=["summary", "bounds", "columns", "table", "add", "delete", "import", "meta", "clusters"])
def test_damage_in_the_middle_of_the_database_is_explained(damaged, use):
    # SQLite only says "database disk image is malformed", and then the window does not open or a button does nothing
    with pytest.raises(ValueError, match=r"market\.db is damaged .*move it to another folder and import the candles again"):
        use()


def test_database_in_use_by_another_program_is_not_called_damaged(tmp_path):
    # The advice for a damaged one is to move it away: here it would lose good candles
    (tmp_path / "SQLite").mkdir()
    env = dict(os.environ, PYTHONPATH=os.path.dirname(dsh.__file__))
    with closing(sqlite3.connect(tmp_path / "SQLite" / "market.db", isolation_level=None)) as other:
        other.execute("BEGIN EXCLUSIVE")
        start = subprocess.run([sys.executable, "-c", "import dataSourceHandler"], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert "database is locked" in start.stderr.strip().splitlines()[-1]
    assert "damaged" not in start.stderr


@pytest.mark.parametrize("tables_left", [1, 10, 19])
def test_start_completes_a_database_that_an_old_version_left_unfinished(binance, tmp_path, monkeypatch, tables_left):
    # Before the tables were created all at once, closing the first start left some of them, without any row
    created = [sql for (sql,) in dsh.dataBase.execute("SELECT sql FROM sqlite_master WHERE type='table'")]
    every = "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
    (tmp_path / "SQLite").mkdir()
    with closing(sqlite3.connect(tmp_path / "SQLite" / "market.db")) as unfinished:
        for sql in sorted(created, key=lambda sql: "rawData_1d_s" not in sql)[:tables_left]:
            unfinished.execute(sql)
    monkeypatch.setattr(dsh, "baseAdress", str(tmp_path))
    dsh.startupSQLiteDataSources()
    with closing(sqlite3.connect(tmp_path / "SQLite" / "market.db")) as database:
        assert database.execute(every).fetchall() == dsh.dataBase.execute(every).fetchall()
        for (table,) in database.execute(every).fetchall():
            assert database.execute(f"SELECT COUNT(*) FROM {table}").fetchone() == (1 if "meta" in table else 0,)


@pytest.mark.parametrize("interval", INTERVALS)
def test_import_stores_every_closed_candle_once(binance, interval):
    dsh.ImportRawData(50, [interval], True)
    assert open_times(interval) == expected_times(interval, 50)


@pytest.mark.parametrize("spot, market, host, price", [
    (True, "s", "https://api.binance.com/", "1.0"),
    (False, "f", "https://fapi.binance.com/", "2.0"),
])
def test_import_uses_a_single_source(binance, spot, market, host, price):
    dsh.ImportRawData(50, ["1h"], spot)
    assert all(url.startswith(host) for url in binance.urls)
    assert {row[0] for row in dsh.GetDataArray_SQL_AllCols(f"rawData_1h_{market}")} == {price}


@pytest.mark.parametrize("function", ["ImportRawData", "UpdateRawData"])
def test_more_days_than_there_are_ask_for_the_whole_history(binance, monkeypatch, function):
    starts = []
    monkeypatch.setattr(dsh, "FetchCandles", lambda interval, start, *_: starts.append(start) or [[1, 1, 1, 1, 1, 1, 1, TODAY - DAY]])
    getattr(dsh, function)(99_999, ["1d"], True)
    assert starts == [0]  # Binance answers with an error to a time before 1970


def test_import_reuses_one_connection(binance):
    # A new connection for each page made a 1000 day import take minutes
    dsh.ImportRawData(50, INTERVALS, True)
    assert len(binance.sessions) > 5
    assert len({id(session) for session in binance.sessions}) == 1


@pytest.mark.parametrize("function", ["ImportRawData", "UpdateRawData"])
def test_import_does_not_use_the_connection_of_an_old_one(binance, monkeypatch, function):
    # after the computer slept that connection is dead, the first request would fail or wait 30 s for nothing
    requests_before_closing = []
    monkeypatch.setattr(dsh.binanceSession, "close", lambda: requests_before_closing.append(len(binance.urls)))
    getattr(dsh, function)(5, ["1h", "15m"], True)
    assert requests_before_closing == [0] and len(binance.urls) == 3  # one new connection for the whole import


def test_import_reports_each_page(binance, monkeypatch):
    pages = []
    monkeypatch.setattr(dsh, "onPage", lambda interval, count: pages.append((interval, count)), raising=False)
    dsh.ImportRawData(50, ["1d", "1h"], True)
    assert pages == [("1d", 50), ("1h", 1000), ("1h", 50 * 24 + 10)]


def test_import_replaces_previous_data(binance):
    dsh.ImportRawData(5, ["1h"], True)
    dsh.ImportRawData(2, ["1h"], True)
    assert open_times("1h") == expected_times("1h", 2)


def test_failed_import_keeps_every_table(binance, waits):
    dsh.ImportRawData(5, INTERVALS, True)
    before = {i: dsh.GetDataArray_SQL_AllCols(f"rawData_{i}_s") for i in INTERVALS}
    binance.fail_interval = "15m"
    with pytest.raises(dsh.req.HTTPError):
        dsh.ImportRawData(2, INTERVALS, True)
    assert {i: dsh.GetDataArray_SQL_AllCols(f"rawData_{i}_s") for i in INTERVALS} == before


def test_failed_write_keeps_every_table(binance):
    dsh.ImportRawData(5, INTERVALS, True)
    before = open_times("1d")
    good = [["1", "1", "1", "1", "1", 1, "1", DAY]]
    with pytest.raises(sqlite3.Error):
        dsh.StoreRawData({"1d": good, "1h": good + good}, True, replace=True)
    assert open_times("1d") == before


def test_failed_write_keeps_old_table_without_open_time(binance):
    # Rebuilding drops the old table, so that has to be rolled back too
    dsh.cursor.execute("DROP TABLE rawData_1d_s")
    dsh.cursor.execute(f"CREATE TABLE rawData_1d_s({OLD_COLUMNS})")
    dsh.cursor.execute("INSERT INTO rawData_1d_s VALUES (1,1,1,1,1,1,1)")
    dsh.dataBase.commit()
    duplicated = [["1", "1", "1", "1", "1", 1, "1", DAY]] * 2
    with pytest.raises(sqlite3.Error):
        dsh.StoreRawData({"1d": duplicated}, True, replace=True)
    assert dsh.GetDataArray_SQL_AllCols("rawData_1d_s") == [(1, 1, 1, 1, 1, 1, 1)]


def test_candles_without_open_time_say_what_to_do(binance):
    # The database of an older version: "no such column: openTime" does not help whoever is at the window
    dsh.cursor.execute("DROP TABLE rawData_1h_s")
    dsh.cursor.execute(f"CREATE TABLE rawData_1h_s({OLD_COLUMNS})")
    dsh.dataBase.commit()
    for table, columns in [("rawData_1h_s", "openTime,high,low"), ("rawData_1h_s WHERE openTime >= 0", "high,low")]:
        with pytest.raises(ValueError, match='1h candles are from an older version.*"Update and Predict"'):
            dsh.GetDataArray_SQL(table, columns)
    for table, columns in [("rawData_1h_s", "wrong"), ("rawData_1d_s", "openTime,wrong"), ("proc_Ord0_Data_1h_s", "openTime")]:
        with pytest.raises(sqlite3.OperationalError, match="no such column"):  # any other error stays as it is
            dsh.GetDataArray_SQL(table, columns)


def test_last_candle_is_stored_with_all_its_trades(binance, monkeypatch):
    # Binance can add trades to a candle for a moment after its end, and a stored candle is never asked for again
    monkeypatch.setattr("time.sleep", lambda seconds: setattr(binance, "now", binance.now + round(seconds * 1000)))
    binance.settling = 500
    binance.now = NOW - 5 * MINUTE  # 10:15, the 10:00 candle has just ended
    dsh.UpdateRawData(1, ["15m"], True)
    *_, last = dsh.GetDataArray_SQL("rawData_15m_s", "openTime, volume")
    assert last == (NOW - 20 * MINUTE, "10")


def test_empty_download_is_an_error_and_keeps_data(binance):
    dsh.ImportRawData(5, ["1h"], True)
    binance.missing = {("1h", t) for t in expected_times("1h", 5) + [TODAY + 10 * STEP["1h"]]}
    with pytest.raises(RuntimeError):
        dsh.ImportRawData(5, ["1h"], True)
    assert open_times("1h") == expected_times("1h", 5)


def test_update_appends_only_new_candles(binance):
    dsh.ImportRawData(20, INTERVALS, True)
    binance.now += 15 * DAY
    dsh.UpdateRawData(20, INTERVALS, True)
    for interval in INTERVALS:
        assert open_times(interval) == [
            t for t in range((TODAY - 20 * DAY), binance.now - STEP[interval] + 1, STEP[interval])]


def test_update_twice_adds_nothing(binance):
    dsh.UpdateRawData(3, ["15m"], True)
    dsh.UpdateRawData(3, ["15m"], True)
    assert open_times("15m") == expected_times("15m", 3)


def test_update_with_more_days_fills_older_candles_in_order(binance):
    dsh.UpdateRawData(3, ["1h"], True)
    dsh.UpdateRawData(60, ["1h"], True)
    assert open_times("1h") == expected_times("1h", 60)


def test_update_continues_past_exchange_outage(binance):
    outage = {TODAY - DAY + i * STEP["1h"] for i in range(3)}
    binance.missing = {("1h", t) for t in outage}
    dsh.UpdateRawData(60, ["1h"], True)
    assert open_times("1h") == [t for t in expected_times("1h", 60) if t not in outage]


@pytest.mark.parametrize("columns, values", [
    (OLD_COLUMNS, "1,1,1,1,1,1,1"),
    # What ALTER TABLE ... ADD COLUMN leaves behind: the column exists but is not a key
    (OLD_COLUMNS + ",openTime", "1,1,1,1,1,1,1,NULL"),
])
@pytest.mark.parametrize("function", ["ImportRawData", "UpdateRawData"])
def test_tables_without_open_time_key_are_rebuilt(binance, function, columns, values):
    dsh.cursor.execute("DROP TABLE rawData_1h_s")
    dsh.cursor.execute(f"CREATE TABLE rawData_1h_s({columns})")
    dsh.cursor.execute(f"INSERT INTO rawData_1h_s VALUES ({values})")
    dsh.dataBase.commit()
    getattr(dsh, function)(3, ["1h"], True)
    assert open_times("1h") == expected_times("1h", 3)
    with pytest.raises(sqlite3.IntegrityError):
        dsh.cursor.execute("INSERT INTO rawData_1h_s VALUES (1,1,1,1,1,1,1,?)", (TODAY,))
    dsh.dataBase.rollback()


def test_summary_reports_last_update_candles_and_days(binance):
    assert dsh.GetRawDataSummary("1h", True)["lastUpdate"] is None
    dsh.ImportRawData(2, ["1h"], True)
    summary = dsh.GetRawDataSummary("1h", True)
    count = 2 * 24 + 10
    assert summary["rawCount"] == count
    assert summary["rawDays"] == pytest.approx(count / 24)
    assert summary["lastUpdate"] == dsh.datetime.fromtimestamp(NOW / 1000).strftime("%d-%m-%Y %H:%M")


# ---- failures in the middle of a long import

@pytest.fixture
def waits(monkeypatch):
    """The seconds that a download waited, without waiting."""
    seconds = []
    monkeypatch.setattr("time.sleep", seconds.append)
    return seconds


def web_page():
    """A real answer with status 200 that is not JSON, as sent by a proxy or a hotel network."""
    response = dsh.req.Response()
    response.status_code = 200
    response._content = b"<html>Please sign in</html>"
    return response


@pytest.mark.parametrize("fault", [
    FakeResponse({"code": -1003}, 429),
    FakeResponse("", 500),
    FakeResponse("<html>Bad gateway</html>", 502),
    FakeResponse("", 503),
    dsh.req.ConnectionError("connection reset"),
    dsh.req.ReadTimeout("no answer"),
    dsh.req.exceptions.ChunkedEncodingError("the answer was cut"),
    dsh.req.exceptions.ContentDecodingError("the answer is damaged"),
    web_page(),
    FakeResponse("", 429, {"Retry-After": "Wed, 23 Dec 2026 23:00:00 GMT"}),  # the other form that HTTP allows
])
def test_import_survives_a_passing_failure(binance, waits, fault):
    binance.faults = {3: fault}
    dsh.ImportRawData(100, ["1h"], True)
    assert open_times("1h") == expected_times("1h", 100)
    assert 0 < sum(waits) <= 5


def test_import_waits_as_long_as_binance_asks(binance, waits):
    binance.faults = {3: FakeResponse({"code": -1003}, 429, {"Retry-After": "37"})}
    dsh.ImportRawData(100, ["1h"], True)
    assert open_times("1h") == expected_times("1h", 100)
    assert 37 <= sum(waits) < 42


@pytest.mark.parametrize("fault", [
    FakeResponse({"code": -1121}, 400),
    FakeResponse({"code": -1003}, 429, {"Retry-After": "7200"}),  # nobody waits two hours for a window
])
def test_import_gives_up_when_trying_again_is_no_use(binance, waits, fault):
    binance.faults = {3: fault}
    with pytest.raises(dsh.req.HTTPError):
        dsh.ImportRawData(100, ["1h"], True)
    assert len(binance.urls) == 3 and waits == []


@pytest.mark.parametrize("request_number", [1, 3])
@pytest.mark.parametrize("status, reason", [
    (403, "a firewall or a VPN"),
    (418, "blocked this internet address for some time"),  # more requests make it longer
    (451, "this country or network"),
])
def test_refusal_is_explained_and_not_tried_again(binance, waits, status, reason, request_number):
    binance.faults = {request_number: FakeResponse("", status, {"Retry-After": "37"})}
    with pytest.raises(dsh.req.RequestException, match=reason):  # what the backtest and the forward test expect
        dsh.ImportRawData(100, ["1h"], True)
    assert len(binance.urls) == request_number and waits == []


def test_import_gives_up_after_some_attempts(binance, waits):
    dsh.ImportRawData(5, ["1h"], True)
    binance.faults = {n: dsh.req.ConnectionError("no network") for n in range(5, 100)}
    with pytest.raises(dsh.req.ConnectionError):
        dsh.ImportRawData(100, ["1h"], True)
    assert 2 < len(binance.urls) < 15 and sum(waits) < 60
    assert open_times("1h") == expected_times("1h", 5)


def test_window_answers_while_the_download_waits(binance, waits, monkeypatch):
    calls = []
    monkeypatch.setattr(dsh, "onPage", lambda interval, count: calls.append((interval, count)))
    binance.faults = {3: FakeResponse({"code": -1003}, 429, {"Retry-After": "20"})}
    dsh.ImportRawData(50, ["1h"], True)
    assert max(waits) <= 1
    assert calls.count(("1h", 1000)) >= 20


def test_window_answers_while_the_last_candle_is_not_final(binance, waits, monkeypatch):
    calls = []
    monkeypatch.setattr(dsh, "onPage", lambda interval, count: calls.append((interval, count)))
    binance.now = NOW - 5 * MINUTE  # 10:15, the 10:00 candle has just ended
    dsh.ImportRawData(1, ["15m"], True)
    assert waits and max(waits) <= 1
    assert calls[:-1] == [("15m", 0)] * len(waits)


@pytest.mark.parametrize("passed", [0, 2, dsh.FINAL_AFTER, 60])
def test_only_the_rest_of_the_time_until_the_last_candle_is_final_is_waited(binance, waits, passed):
    binance.now = NOW - 5 * MINUTE + passed * 1000
    dsh.ImportRawData(1, ["15m"], True)
    assert sum(waits) == max(0, dsh.FINAL_AFTER - passed)


def test_without_network_the_first_request_fails_at_once(binance, waits):
    # nothing was downloaded yet, so there is nothing to lose
    binance.faults = {1: dsh.req.ConnectionError("no network")}
    with pytest.raises(dsh.req.ConnectionError):
        dsh.ImportRawData(5, ["1h"], True)
    assert waits == []


@pytest.mark.parametrize("function", [dsh.ImportRawData, dsh.UpdateRawData])
@pytest.mark.parametrize("status, headers, seconds", [(429, {"Retry-After": "7"}, 7), (503, {}, 1)])
def test_first_request_is_tried_again_when_binance_is_busy(binance, waits, function, status, headers, seconds):
    # any answer proves that there is a network, so it is not the case above
    binance.faults = {1: FakeResponse("", status, headers)}
    function(5, ["1h"], True)
    assert open_times("1h") == expected_times("1h", 5)
    assert sum(waits) == seconds and max(waits) <= 1


def test_no_request_waits_for_ever(binance):
    # a connection that stays open without an answer would leave the import at the same candle count
    dsh.ImportRawData(5, ["1h"], True)
    assert len(binance.timeouts) == 2
    assert all(timeout and timeout <= 60 for timeout in binance.timeouts)


# ---- two programs on the same database

def database_path():
    return dsh.dataBase.execute("PRAGMA database_list").fetchone()[2]


def test_import_waits_for_another_program_that_is_writing(binance):
    with closing(sqlite3.connect(database_path(), isolation_level=None, check_same_thread=False)) as other:
        other.execute("BEGIN IMMEDIATE")
        release = threading.Timer(.5, other.execute, ["COMMIT"])
        release.start()
        try:
            dsh.ImportRawData(3, ["1h"], True)
        finally:
            release.join()
    assert open_times("1h") == expected_times("1h", 3)


def test_two_programs_can_create_the_same_database(tmp_path, monkeypatch):
    created = [sql for (sql,) in dsh.dataBase.execute("SELECT sql FROM sqlite_master WHERE type='table'")]
    (tmp_path / "SQLite").mkdir()
    path = tmp_path / "SQLite" / "market.db"
    with closing(sqlite3.connect(path, isolation_level=None, check_same_thread=False)) as other:
        other.execute("BEGIN IMMEDIATE")
        for sql in created:
            other.execute(sql)
        other.execute("INSERT INTO meta_PDD_1d VALUES ('of the other program', 0)")
        release = threading.Timer(.5, other.execute, ["COMMIT"])
        release.start()
        monkeypatch.setattr(dsh, "baseAdress", str(tmp_path))
        try:
            dsh.startupSQLiteDataSources()  # sees no tables before the other program ends
        finally:
            release.join()
        assert other.execute("SELECT lastUpdateDate FROM meta_PDD_1d").fetchall() == [("of the other program",)]


def lock_of_another_program():
    other = sqlite3.connect(database_path() + "-busy", isolation_level=None)
    other.execute("BEGIN EXCLUSIVE")
    return closing(other)


def test_only_one_program_works_at_a_time():
    with lock_of_another_program():
        with pytest.raises(ValueError, match="another window of the program is working"):
            with dsh.OnlyThisProgram():
                pytest.fail("both would write")
    with dsh.OnlyThisProgram():
        with dsh.OnlyThisProgram():  # a job made of other jobs
            pass
        with pytest.raises(sqlite3.OperationalError, match="locked"):  # still kept until the first one ends
            with closing(sqlite3.connect(database_path() + "-busy", timeout=0)) as other:
                other.execute("BEGIN EXCLUSIVE")


def test_a_broken_disk_is_not_called_another_window(monkeypatch):
    class Broken:
        def execute(self, command):
            raise sqlite3.OperationalError("disk I/O error")

        def close(self):
            pass

    with monkeypatch.context() as patch:
        patch.setattr(dsh.sql, "connect", lambda *_, **__: Broken())
        with pytest.raises(sqlite3.OperationalError, match="disk I/O error"):
            with dsh.OnlyThisProgram():
                pytest.fail("without the lock another window could write too")


@pytest.mark.skipif(sys.platform != "win32", reason="the certificates of Windows")
def test_certificates_that_were_added_to_windows_are_trusted(monkeypatch):
    """An antivirus, or the network of a company, that opens the secure connections adds its own one there, and requests does not know it."""
    added = ssl.create_default_context(cafile=dsh.req.certs.where()).get_ca_certs(binary_form=True)[0]
    monkeypatch.setattr(ssl, "enum_certificates", lambda store: [(added, "x509_asn", True)] if store == "ROOT" else [])
    adapter = dsh.WindowsCertificates()
    for manager in (adapter.poolmanager, adapter.proxy_manager_for("http://proxy:8080")):
        context = manager.connection_pool_kw["ssl_context"]
        assert context.get_ca_certs(binary_form=True) == [added]
        assert (context.verify_mode, context.check_hostname) == (ssl.CERT_REQUIRED, True)
        assert not context.verify_flags & ssl.VERIFY_X509_STRICT  # many of them are incomplete
    for url in (dsh.SPOT_URL, dsh.FUTURES_URL):
        assert isinstance(dsh.binanceSession.get_adapter(url), dsh.WindowsCertificates)


def test_a_damaged_certificate_in_windows_does_not_stop_the_program(monkeypatch):
    create = ssl.create_default_context

    def damaged(**options):
        if not options:
            raise ssl.SSLError("not enough data")  # what older versions of Python do
        return create(**options)

    monkeypatch.setattr(ssl, "create_default_context", damaged)
    assert len(dsh.WindowsCertificates().context.get_ca_certs()) > 50  # the list of requests


def test_folder_that_can_not_be_written_is_explained(tmp_path, monkeypatch):
    monkeypatch.setattr(dsh, "baseAdress", str(tmp_path))  # without the folder SQLite, the same error as without permission
    with pytest.raises(ValueError, match="can not write in its folder, move it to another one") as error:
        with dsh.OnlyThisProgram():
            pytest.fail("without the lock another window could write too")
    # not Documents nor the Desktop: OneDrive has them in many computers, and would send the database again after each update
    assert f"such as {os.path.expanduser('~')}. " in str(error.value)


@pytest.mark.parametrize("folder", [True, False])
def test_first_start_in_a_folder_that_can_not_be_written_is_explained(tmp_path, folder):
    """There is no window yet, the last line of the console is all that is read."""
    block = "import dataSourceHandler"
    if folder:
        (tmp_path / "SQLite" / "market.db").mkdir(parents=True)  # SQLite gives the same error as without permission
    else:
        block = "import os\ndef makedirs(*args, **options): raise PermissionError(13, 'Access is denied')\nos.makedirs = makedirs\n" + block
    env = dict(os.environ, PYTHONPATH=os.path.dirname(dsh.__file__))
    start = subprocess.run([sys.executable, "-c", block], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert "can not write in its folder, move it to another one" in start.stderr.strip().splitlines()[-1]


def test_database_that_can_only_be_read_is_explained(tmp_path):
    # The lock can be taken when its file is there from a program with permission, the error comes when the candles are stored
    path = tmp_path / "market.db"
    with closing(sqlite3.connect(path)) as candles:
        candles.execute("CREATE TABLE candles(x)")
    path.chmod(0o444)
    with closing(sqlite3.connect(path)) as candles, pytest.raises(ValueError, match="can not write in its folder"):
        with dsh.OnlyThisProgram():
            candles.execute("INSERT INTO candles VALUES (1)")
    with lock_of_another_program():  # the lock was given back
        pass


def candles(count, first=0):
    return [("1", "2", "3", str(i), "5", 6, "7", i) for i in range(first, first + count)]


@pytest.mark.parametrize("count, pauses", [(0, 0), (1, 0), (10, 0), (11, 1), (25, 2), (30, 2)])
def test_tables_are_stored_and_read_in_parts(monkeypatch, count, pauses):
    calls = []
    monkeypatch.setattr(dsh, "ROWS_AT_ONCE", 10)
    monkeypatch.setattr(dsh, "onRows", lambda: calls.append(1))
    dsh.DeleteLibrary_SQL("rawData_1d_s")
    dsh.AddData2DArray_SQL("rawData_1d_s", candles(count))
    assert len(calls) == pauses
    assert dsh.GetDataArray_SQL_AllCols("rawData_1d_s") == candles(count)
    assert len(calls) == 2 * pauses
    assert dsh.GetDataArray_SQL("rawData_1d_s", "openTime,close") == [(i, str(i)) for i in range(count)]
    assert len(calls) == 3 * pauses


def test_table_is_whole_when_another_one_is_read_between_its_parts(monkeypatch):
    """The window answers there. With only one cursor the rest of the table would be missing, without any error."""
    dsh.DeleteLibrary_SQL("rawData_1d_s")
    dsh.AddData2DArray_SQL("rawData_1d_s", candles(25))
    monkeypatch.setattr(dsh, "ROWS_AT_ONCE", 10)
    monkeypatch.setattr(dsh, "onRows", lambda: dsh.cursor.execute("SELECT 1").fetchall())
    assert dsh.GetDataArray_SQL_AllCols("rawData_1d_s") == candles(25)
    assert dsh.GetDataArray_SQL("rawData_1d_s", "openTime") == [(i,) for i in range(25)]


@pytest.mark.parametrize("store", [
    lambda: dsh.AddData2DArray_SQL("rawData_1d_s", candles(25, 100)),
    lambda: dsh.StoreRawData({"1d": candles(25, 100)}, True, False),
    lambda: dsh.StoreRawData({"1d": candles(25, 100)}, True, True),
])
def test_stopping_in_the_middle_of_a_table_changes_nothing(monkeypatch, store):
    """The window can be closed there."""
    dsh.DeleteLibrary_SQL("rawData_1d_s")
    dsh.AddData2DArray_SQL("rawData_1d_s", candles(5))
    summary = dsh.GetRawDataSummary("1d", True)
    monkeypatch.setattr(dsh, "ROWS_AT_ONCE", 10)
    stored = []

    def stop():
        stored.append(dsh.dataBase.execute("SELECT COUNT(*) FROM rawData_1d_s WHERE openTime >= 100").fetchone())
        raise SystemExit

    monkeypatch.setattr(dsh, "onRows", stop)
    with pytest.raises(SystemExit):
        store()
    monkeypatch.undo()
    assert stored == [(10,)]  # it was in the middle
    assert not dsh.dataBase.in_transaction
    assert dsh.GetDataArray_SQL_AllCols("rawData_1d_s") == candles(5)
    assert dsh.GetRawDataSummary("1d", True) == summary


def test_program_that_fails_leaves_the_others_work():
    with pytest.raises(SystemExit):
        with dsh.OnlyThisProgram():
            raise SystemExit  # the window was closed
    with lock_of_another_program():
        pass


def during_the_download(binance, monkeypatch, action):
    """Runs action once, after this program saw which candles it needs and before it stores them."""
    pending = [action]
    monkeypatch.setattr(dsh, "onPage", lambda *page: pending and pending.pop()())


def store_elsewhere(sql, rows=()):
    with closing(sqlite3.connect(database_path())) as other, other:
        other.executemany(sql, rows) if rows else other.execute(sql)


def test_two_updates_at_the_same_time_store_each_candle_once(binance, monkeypatch):
    dsh.ImportRawData(5, ["1h"], True)
    binance.now += DAY
    new = [["1.0", "1.0", "1.0", "1.0", "10", 5, "4", t] for t in expected_times("1h", 5, binance.now) if t > open_times("1h")[-1]]
    during_the_download(binance, monkeypatch, lambda: store_elsewhere("INSERT INTO rawData_1h_s VALUES (?,?,?,?,?,?,?,?)", new))
    dsh.UpdateRawData(5, ["1h"], True)
    assert open_times("1h") == expected_times("1h", 6, binance.now)


def test_update_leaves_no_hole_if_another_program_shortens_the_data(binance, monkeypatch):
    dsh.ImportRawData(20, ["1h"], True)
    during_the_download(binance, monkeypatch, lambda: store_elsewhere(f"DELETE FROM rawData_1h_s WHERE openTime < {TODAY - 2 * DAY}"))
    dsh.UpdateRawData(40, ["1h"], True)
    assert open_times("1h") == expected_times("1h", 40)


# ---- writes that fail

def test_failed_write_stores_none_of_its_rows(binance):
    with pytest.raises(sqlite3.Error):
        dsh.AddData2DArray_SQL("meta_PDD_1d", [("first", 1), ("too short",)])
    dsh.DeleteLibrary_SQL("rawData_1h_s")  # any later write
    assert dsh.GetDataArray_SQL("meta_PDD_1d", "COUNT(*)") == [(1,)]


@pytest.mark.parametrize("write", [
    lambda: dsh.AddData2DArray_SQL("meta_PDD_1d", [("first", 1), ("too short",)]),
    lambda: dsh.DeleteLibrary_SQL("rawData_1h_s"),
    lambda: dsh.SetPersistenceMeta_SQL("1d", "01-12-2025", 0),
])
def test_import_works_after_a_failed_write(binance, write):
    timeout = dsh.dataBase.execute("PRAGMA busy_timeout").fetchone()[0]
    dsh.dataBase.execute("PRAGMA busy_timeout=1")
    with closing(sqlite3.connect(database_path(), isolation_level=None)) as other:
        other.execute("BEGIN IMMEDIATE")
        with pytest.raises(sqlite3.Error):
            write()
    dsh.dataBase.execute(f"PRAGMA busy_timeout={timeout}")
    dsh.ImportRawData(3, ["1h"], True)
    assert open_times("1h") == expected_times("1h", 3)


# ---- details of the download and of what is stored

def test_candle_columns_are_stored_in_the_order_of_the_table(binance):
    binance.faults = {2: FakeResponse([[TODAY - DAY, "open", "high", "low", "close", "volume", TODAY - 1, "quote", 7, "taker", "x", "x"]])}
    dsh.ImportRawData(1, ["1d"], True)
    assert dsh.GetDataArray_SQL_AllCols("rawData_1d_s") == [("open", "high", "low", "close", "volume", 7, "taker", TODAY - DAY)]


def test_download_of_exactly_one_page_stores_every_candle(binance):
    hour = STEP["1h"]
    binance.now = TODAY + 2000 * hour
    for count in (dsh.PAGE_LIMIT - 1, dsh.PAGE_LIMIT, dsh.PAGE_LIMIT + 1):
        rows = dsh.FetchCandles("1h", TODAY, TODAY + (count - 1) * hour, True)
        assert [row[-1] for row in rows] == [TODAY + i * hour for i in range(count)]


def test_download_of_a_single_candle(binance):
    # both bounds are inclusive
    assert [row[-1] for row in dsh.FetchCandles("1h", TODAY, TODAY, True)] == [TODAY]


def test_update_date_is_the_local_time_if_no_other_is_given(binance):
    dsh.StoreRawData({"1d": [["1", "1", "1", "1", "1", 1, "1", DAY]]}, True, replace=True)
    stored = dsh.datetime.strptime(dsh.GetRawDataSummary("1d", True)["lastUpdate"], "%d-%m-%Y %H:%M")
    assert 0 <= (dsh.datetime.now() - stored).total_seconds() < 120


def test_futures_and_spot_are_stored_apart(binance):
    dsh.ImportRawData(3, ["1h"], True)
    dsh.UpdateRawData(2, ["1h"], False)
    assert open_times("1h", "s") == expected_times("1h", 3)
    assert open_times("1h", "f") == expected_times("1h", 2)
    assert dsh.GetRawDataSummary("1h", False)["rawCount"] == 2 * 24 + 10


def test_meta_data_describes_the_stored_candles(binance):
    dsh.ImportRawData(3, ["15m"], True)
    dsh.UpdateRawData(4, ["15m"], True)
    (date, end, count, _), = dsh.GetDataArray_SQL_AllCols("rawData_15m_meta_s")
    assert count == len(expected_times("15m", 4))
    assert end == NOW - 5 * MINUTE - 1  # the last closed candle ended at 10:15
    assert date == dsh.datetime.fromtimestamp(NOW / 1000).strftime("%d-%m-%Y %H:%M")


def test_summary_counts_the_processed_candles(binance):
    dsh.DeleteLibrary_SQL("proc_Ord0_Data_1h_s")
    dsh.AddData2DArray_SQL("proc_Ord0_Data_1h_s", [(1,) * 10] * 36)
    summary = dsh.GetRawDataSummary("1h", True)
    dsh.DeleteLibrary_SQL("proc_Ord0_Data_1h_s")
    assert (summary["processedCount"], summary["processedDays"]) == (36, 1.5)


def test_persistence_meta_is_stored_by_period():
    before = {p: dsh.GetDataArray_SQL_AllCols(f"meta_PDD_{p}") for p in ("1d", "1w")}
    dsh.SetPersistenceMeta_SQL("1w", "23-12-2026", 141)
    assert dsh.GetDataArray_SQL("meta_PDD_1w", "lastUpdateDate,dataCount") == [("23-12-2026", 141)]
    assert dsh.GetDataArray_SQL_AllCols("meta_PDD_1d") == before["1d"]
    dsh.SetPersistenceMeta_SQL("1w", *before["1w"][0])


def test_written_rows_are_seen_by_other_programs(binance):
    dsh.AddData2DArray_SQL("rawData_1d_s", [["1", "1", "1", "1", "1", 1, "1", DAY]])
    with closing(sqlite3.connect(database_path())) as other:
        assert other.execute("SELECT openTime FROM rawData_1d_s").fetchall() == [(DAY,)]
        dsh.DeleteLibrary_SQL("rawData_1d_s")
        assert other.execute("SELECT openTime FROM rawData_1d_s").fetchall() == []


# ---- indicators of candles that were replaced

PROCESSED = {f"{table}_{interval}_s": interval for interval in INTERVALS
             for table in ("proc_Ord0_Data", "proc_Ord1_Data", "secondOrderDelta", "operatorAnalysis")}
PROCESSED |= {"persistenceDistance_1d": "15m", "persistenceDistance_1w": "1h"}  # with the candles they come from
NESTED = "nestedVertexComputation_1h_15min_s"  # one row for each 1h candle, from the 1h and the 15m ones


@pytest.fixture
def processed(binance):
    """Three days of candles with one row in each processed table for each of them."""
    def rows(table):
        return dsh.GetDataArray_SQL(table, "COUNT(*)")[0][0]

    def process():
        for table, interval in {**PROCESSED, NESTED: "1h"}.items():
            columns = len(dsh.dataBase.execute(f"PRAGMA table_info({table})").fetchall())
            dsh.DeleteLibrary_SQL(table)
            dsh.AddData2DArray_SQL(table, [(row,) * columns for row in range(len(open_times(interval)))])

    dsh.ImportRawData(3, INTERVALS, True)
    process()
    yield rows
    for table in [*PROCESSED, NESTED]:
        dsh.DeleteLibrary_SQL(table)


def test_import_of_other_candles_leaves_no_indicators_of_the_old_ones(binance, processed):
    # One day later there are as many candles as before, so the number of rows does not show that the indicators are old
    binance.now += DAY
    dsh.ImportRawData(3, INTERVALS, True)
    assert [len(open_times(i)) for i in INTERVALS] == [len(expected_times(i, 3)) for i in INTERVALS]
    assert {table: processed(table) for table in [*PROCESSED, NESTED]} == dict.fromkeys([*PROCESSED, NESTED], 0)


def test_import_of_one_interval_keeps_the_indicators_of_the_others(binance, processed):
    before = {table: processed(table) for table in PROCESSED}
    dsh.ImportRawData(3, ["15m"], True)
    assert {table: processed(table) for table in PROCESSED} == {t: 0 if i == "15m" else before[t] for t, i in PROCESSED.items()}
    assert processed(NESTED) == 0


def test_import_of_futures_keeps_the_spot_indicators(binance, processed):
    dsh.ImportRawData(3, INTERVALS, False)
    assert all(processed(table) > 0 for table in [*PROCESSED, NESTED])


def test_failed_write_keeps_the_indicators(binance, processed):
    good = ["1", "1", "1", "1", "1", 1, "1", DAY]
    with pytest.raises(sqlite3.Error):
        dsh.StoreRawData({"1h": [good, good]}, True, replace=True)
    assert all(processed(table) > 0 for table in [*PROCESSED, NESTED])


def test_update_keeps_the_indicators(binance, processed):
    # New candles change the number of rows, which every reader compares
    binance.now += DAY
    dsh.UpdateRawData(3, INTERVALS, True)
    assert all(0 < processed(table) < len(open_times(interval)) for table, interval in PROCESSED.items())


def test_candles_without_time_are_replaced_with_their_indicators(binance, processed):
    dsh.cursor.execute("ALTER TABLE rawData_1h_s RENAME COLUMN openTime TO number")  # like the tables of old versions
    dsh.dataBase.commit()
    dsh.UpdateRawData(3, ["1h"], True)
    assert open_times("1h") == expected_times("1h", 3)
    assert processed("proc_Ord0_Data_1h_s") == 0 < processed("proc_Ord0_Data_15m_s")


# ---- ReadRunningCandle

@pytest.fixture
def running(monkeypatch):
    """Binance some seconds after 00:00, with a candle that started then."""
    monkeypatch.setattr(dsh, "runningCandle", "old")

    def read(seconds, candle=(NOW, "100", "103", "99", "101", "7")):
        answers = {"/klines": [list(candle)], "/time": {"serverTime": NOW + int(seconds * 1000)}}
        monkeypatch.setattr(dsh, "GetBinance", lambda path, params, spot: answers[path])
        dsh.ReadRunningCandle()
        return dsh.runningCandle
    return read


def test_running_candle_is_kept_with_the_time_that_passed(running):
    assert running(300) == (NOW, 103, 99, 101, 300_000)
    assert running(901) == (NOW, 103, 99, 101, 900_000)  # it ended between the two answers


def test_running_candle_counts_only_after_a_minute(running):
    """The automatic update comes some seconds after the candle started."""
    assert running(59.9) is None
    assert running(60) is not None


@pytest.mark.parametrize("candle", [(), (NOW, "100", "x", "99", "101"), (NOW, "100", None, "99", "101")])
def test_damaged_running_candle_does_not_stop_anything(running, candle):
    assert running(300, candle) is None


@pytest.mark.parametrize("error", [dsh.req.ConnectionError("no internet"), dsh.Refused("blocked")])
def test_failed_request_forgets_the_old_running_candle(monkeypatch, error):
    monkeypatch.setattr(dsh, "runningCandle", "old")

    def fail(*args):
        raise error
    monkeypatch.setattr(dsh, "GetBinance", fail)
    dsh.ReadRunningCandle()
    assert dsh.runningCandle is None
