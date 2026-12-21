import os

import pytest


class FakeDropdown:
    def __init__(self, value):
        self.value = value

    def get(self):
        return self.value


def test_importing_app_does_not_create_a_model(oracle):
    assert os.listdir("NN") == []


@pytest.mark.parametrize("interval, expected", [
    ("all", [(50, "1d", True), (50, "1h", True), (50, "15m", True)]),
    ("1h", [(50, "1h", True)]),
])
def test_add_data_requests_selected_intervals(oracle, monkeypatch, interval, expected):
    calls = []

    # Same signature as the real function, so a missing argument still fails
    def fake_import(dataAmount, time_interval, spot_true_futures_false):
        calls.append((dataAmount, time_interval, spot_true_futures_false))

    monkeypatch.setattr(oracle.dsh, "ImportRawData", fake_import)
    monkeypatch.setattr(oracle, "dropdown_TimeInterval", FakeDropdown(interval), raising=False)
    monkeypatch.setattr(oracle, "dropdown_Amount", FakeDropdown("50 days"), raising=False)
    oracle.AddData()
    assert calls == expected


def test_process_all_data_fills_every_table(oracle):
    oracle.ProcessAllData()
    for interval, count in (("1d", 60), ("1h", 60), ("15m", 240)):
        for table in ("proc_Ord0_Data", "proc_Ord1_Data", "secondOrderDelta", "operatorAnalysis"):
            assert len(oracle.dsh.GetDataArray_SQL_AllCols(f"{table}_{interval}_s")) == count
    assert len(oracle.dsh.GetDataArray_SQL_AllCols("nestedVertexComputation_1h_15min_s")) == 60


def test_print_raw_data(oracle, capsys):
    oracle.PrintRawData()
    assert "Data rows : 60" in capsys.readouterr().out


def test_print_processed_data(oracle, capsys):
    oracle.ProcessAllData()
    oracle.PrintProcData()
    assert "Data rows : 60" in capsys.readouterr().out


@pytest.mark.parametrize("name", ["DebugFunc_1", "DebugFunc_2", "DebugFunc_3"])
def test_debug_buttons_run(oracle, name):
    oracle.ProcessAllData()
    getattr(oracle, name)()
