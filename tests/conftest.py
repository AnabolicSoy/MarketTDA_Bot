import os
import random
import tempfile

import matplotlib
import pytest

matplotlib.use("Agg")

# The modules resolve the database from the working directory at import time,
# so move to a temporary one before any test imports them.
_workdir = tempfile.mkdtemp(prefix="market_oracle_tests_")
os.mkdir(os.path.join(_workdir, "SQLite"))
os.mkdir(os.path.join(_workdir, "NN"))
os.chdir(_workdir)


class FakeLabel:
    text = ""

    def configure(self, text):
        self.text = text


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
    for (table,) in tables:
        if "meta" not in table:
            dsh.DeleteLibrary_SQL(table)
    dsh.AddData2DArray_SQL("rawData_1d_s", make_candles(60, 86_400_000, 1))
    dsh.AddData2DArray_SQL("rawData_1h_s", make_candles(60, 3_600_000, 2))
    dsh.AddData2DArray_SQL("rawData_15m_s", make_candles(240, 900_000, 3))
    # The labels only exist when the app runs as a script
    for name in ("lb_lastUpdate", "lb_rawCount", "lb_processedCount"):
        monkeypatch.setattr(app, name, [FakeLabel() for _ in range(3)], raising=False)
    return app
