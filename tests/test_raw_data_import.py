import os
import sqlite3
import subprocess
import sys

import pytest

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
    def __init__(self, payload, status=200):
        self.payload = payload
        self.status_code = status

    def json(self):
        return self.payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise dsh.req.HTTPError(f"status {self.status_code}")


class FakeBinance:
    """Serves klines with Binance semantics: inclusive bounds, limit, open candle included."""

    def __init__(self, now):
        self.now = now
        self.urls = []
        self.sessions = []
        self.missing = set()
        self.fail_interval = None

    def get(self, url, params=None, **kwargs):
        self.urls.append(url)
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
            rows.append([t, price, price, price, price, "10", t + step - 1, "0", 5, "4", "0", "0"])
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
        return fake.get(url, params=params)

    monkeypatch.setattr(dsh.req.Session, "request", request)
    return fake


def open_times(interval, market="s"):
    return [row[-1] for row in dsh.GetDataArray_SQL_AllCols(f"rawData_{interval}_{market}")]


def expected_times(interval, days, now=NOW):
    step = STEP[interval]
    return list(range((now // DAY - days) * DAY, now - step + 1, step))


def test_startup_creates_raw_tables_with_unique_open_time_last(tmp_path):
    # Also covers a fresh clone, where the SQLite folder does not exist
    code = "import dataSourceHandler"
    env = dict(os.environ, PYTHONPATH=os.path.dirname(dsh.__file__))
    subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env, check=True, capture_output=True)
    assert os.listdir(tmp_path / "SQLite") == ["market.db"]
    db = sqlite3.connect(tmp_path / "SQLite" / "market.db")
    for interval in INTERVALS:
        for market in "sf":
            table = f"rawData_{interval}_{market}"
            assert db.execute(f"PRAGMA table_info({table})").fetchall()[-1][1] == "openTime"
            insert = f"INSERT INTO {table} VALUES (1,1,1,1,1,1,1,?)"
            db.execute(insert, (DAY,))
            with pytest.raises(sqlite3.IntegrityError):
                db.execute(insert, (DAY,))
    db.close()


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


def test_import_reuses_one_connection(binance):
    # A new connection for each page made a 1000 day import take minutes
    dsh.ImportRawData(50, INTERVALS, True)
    assert len(binance.sessions) > 5
    assert len({id(session) for session in binance.sessions}) == 1


def test_import_reports_each_page(binance, monkeypatch):
    pages = []
    monkeypatch.setattr(dsh, "onPage", lambda interval, count: pages.append((interval, count)), raising=False)
    dsh.ImportRawData(50, ["1d", "1h"], True)
    assert pages == [("1d", 50), ("1h", 1000), ("1h", 50 * 24 + 10)]


def test_import_replaces_previous_data(binance):
    dsh.ImportRawData(5, ["1h"], True)
    dsh.ImportRawData(2, ["1h"], True)
    assert open_times("1h") == expected_times("1h", 2)


def test_failed_import_keeps_every_table(binance):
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
