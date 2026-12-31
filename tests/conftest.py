import os
import random
import shutil
import sys
import tempfile

import matplotlib
import pytest

matplotlib.use("Agg")

# The modules resolve the database from the working directory at import time,
# so move to a temporary one before any test imports them.
_startdir = os.getcwd()
_workdir = tempfile.mkdtemp(prefix="market_oracle_tests_")
os.mkdir(os.path.join(_workdir, "SQLite"))
os.mkdir(os.path.join(_workdir, "NN"))


def pytest_configure(config):
    # Not when this file is loaded: pytest looks for the folder of pytest.ini after that, from the current one
    os.chdir(_workdir)


def pytest_unconfigure(config):
    # Windows does not delete the current directory nor an open database
    dsh = sys.modules.get("dataSourceHandler")
    if dsh:
        dsh.dataBase.close()
    os.chdir(_startdir)
    shutil.rmtree(_workdir, ignore_errors=True)


class FakeLabel:
    text = ""

    def configure(self, text):
        self.text = text


class FakeCheckBox:
    on = False

    def get(self):
        return int(self.on)


class FakeButton:
    state = "normal"

    def configure(self, state):
        self.state = state


class FakeWindow:
    """The part of the main window that an import uses."""

    def __init__(self):
        self.buttons = [FakeButton(), FakeButton()]
        self.updates = 0
        self.on_close = None
        self.close_clicked = False

    def winfo_children(self):
        return self.buttons + [FakeLabel()]

    def protocol(self, name, command):
        assert name == "WM_DELETE_WINDOW"
        self.on_close = command

    def destroy(self):
        pass

    def update(self):
        self.updates += 1
        if self.close_clicked:
            self.on_close()


def make_candles(count, step, seed=0):
    """Rows shaped like rawData_*: open, high, low, close, volume, tradeCount, takerVolume, openTime."""
    rng = random.Random(seed)
    price = 50000.0
    rows = []
    for i in range(count):
        open_ = price
        close = open_ * (1 + rng.uniform(-0.01, 0.01))
        high = max(open_, close) * (1 + rng.uniform(0.001, 0.005))
        low = min(open_, close) * (1 - rng.uniform(0.001, 0.005))
        volume = rng.uniform(100, 1000)
        rows.append([str(open_), str(high), str(low), str(close), str(volume),
                     rng.randint(1000, 9000), str(volume * rng.uniform(0.3, 0.7)), i * step])
        price = close
    return rows


@pytest.fixture
def oracle(monkeypatch):
    import dataSourceHandler as dsh
    import The_Market_Oracle as app

    assert os.path.samefile(dsh.baseAdress, _workdir), "tests must not use the real database"
    tables = dsh.cursor.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    with dsh.dataBase:  # all at once: SQLite waits for the disk at the end of each transaction
        for (table,) in tables:
            if "meta" not in table:
                dsh.cursor.execute(f"DELETE FROM {table}")
        dsh.InsertRows("rawData_1d_s", make_candles(60, 86_400_000, 1))
        dsh.InsertRows("rawData_1h_s", make_candles(60, 3_600_000, 2))
        dsh.InsertRows("rawData_15m_s", make_candles(240, 900_000, 3))
    # The window and its labels only exist when the app runs as a script
    monkeypatch.setattr(app, "rootUI", FakeWindow(), raising=False)
    monkeypatch.setattr(app.uih.ctk, "CTkButton", FakeButton)
    monkeypatch.setattr(dsh, "runningCandle", None)

    def no_internet(*args, **kwargs):
        raise dsh.req.ConnectionError("tests do not use the internet")
    monkeypatch.setattr(dsh.req.Session, "request", no_internet)
    for name in ("lb_lastUpdate", "lb_rawCount", "lb_processedCount"):
        monkeypatch.setattr(app, name, [FakeLabel() for _ in range(3)], raising=False)
    predictions = {"1h": [FakeLabel() for _ in range(5)], "15m": [FakeLabel() for _ in range(3)],
                   "1d": [FakeLabel() for _ in range(3)]}
    monkeypatch.setattr(app, "lb_prediction", predictions, raising=False)
    monkeypatch.setattr(app, "shownCandles", {})
    monkeypatch.setattr(app, "predictedFrom", None)
    monkeypatch.setattr(app, "check_KeepUpdated", FakeCheckBox(), raising=False)
    monkeypatch.setattr(app, "lb_updateFailed", FakeLabel(), raising=False)
    monkeypatch.setattr(app, "lb_news", FakeLabel(), raising=False)
    return app
