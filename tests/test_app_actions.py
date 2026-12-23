import os
from tkinter import messagebox

import pytest

from conftest import make_candles


class FakeDropdown:
    def __init__(self, value):
        self.value = value

    def get(self):
        return self.value


def test_importing_app_does_not_create_a_model(oracle):
    assert os.listdir("NN") == []


def record_calls(monkeypatch, oracle, function, amount, interval="all"):
    calls = []

    # Same signature as the real functions, so a missing argument still fails
    def fake(days, intervals, spot_true_futures_false):
        calls.append((days, intervals, spot_true_futures_false))

    monkeypatch.setattr(oracle.dsh, function, fake)
    monkeypatch.setattr(oracle, "dropdown_TimeInterval", FakeDropdown(interval), raising=False)
    monkeypatch.setattr(oracle, "dropdown_Amount", FakeDropdown(amount), raising=False)
    return calls


@pytest.mark.parametrize("interval, expected", [
    ("all", ["1d", "1h", "15m"]),
    ("1h", ["1h"]),
])
def test_add_data_updates_selected_intervals(oracle, monkeypatch, interval, expected):
    calls = record_calls(monkeypatch, oracle, "UpdateRawData", "50 days", interval)
    oracle.AddData()
    assert calls == [(50, expected, True)]


def test_import_all_data_leaves_deletion_to_the_import(oracle, monkeypatch):
    calls = record_calls(monkeypatch, oracle, "ImportRawData", "1000 days")
    oracle.ImportAllData()
    assert calls == [(1000, ["1d", "1h", "15m"], True)]
    assert len(oracle.dsh.GetDataArray_SQL_AllCols("rawData_1d_s")) == 60


def run_import(oracle, monkeypatch, download):
    """Presses "Add Raw Data" with download in place of the real import."""
    monkeypatch.setattr(oracle.dsh, "UpdateRawData", lambda *args: download())
    monkeypatch.setattr(oracle, "dropdown_TimeInterval", FakeDropdown("all"), raising=False)
    monkeypatch.setattr(oracle, "dropdown_Amount", FakeDropdown("50 days"), raising=False)
    oracle.AddData()


def button_states(oracle):
    return [button.state for button in oracle.rootUI.buttons]


def test_import_shows_progress_and_keeps_the_window_alive(oracle, monkeypatch):
    seen = []

    def download():
        oracle.dsh.onPage("1h", 1000)
        seen.append((oracle.lb_lastUpdate[1].text, oracle.rootUI.updates))

    run_import(oracle, monkeypatch, download)
    assert seen == [(" Downloading : 1000 candles ", 1)]
    assert "Downloading" not in oracle.lb_lastUpdate[1].text


def test_buttons_are_disabled_during_an_import(oracle, monkeypatch):
    # The window answers during the import, so a second click would start another job inside it
    seen = []
    run_import(oracle, monkeypatch, lambda: seen.append(button_states(oracle)))
    assert seen == [["disabled", "disabled"]]
    assert button_states(oracle) == ["normal", "normal"]


def test_failed_import_leaves_the_window_usable(oracle, monkeypatch):
    def download():
        oracle.dsh.onPage("1h", 1000)
        raise ConnectionError("no network")

    with pytest.raises(ConnectionError):
        run_import(oracle, monkeypatch, download)
    assert button_states(oracle) == ["normal", "normal"]
    assert "Downloading" not in oracle.lb_lastUpdate[1].text


@pytest.mark.parametrize("error", [None, ConnectionError("no network")])
def test_import_puts_the_progress_hook_back(oracle, monkeypatch, error):
    # Left in place, it would write to the window during any later download that does not come from it
    before = oracle.dsh.onPage

    def download():
        if error:
            raise error

    try:
        run_import(oracle, monkeypatch, download)
    except ConnectionError:
        pass
    assert oracle.dsh.onPage is before


def test_closing_the_window_stops_the_import(oracle, monkeypatch):
    stored = []

    def download():
        oracle.rootUI.close_clicked = True
        oracle.dsh.onPage("1h", 1000)
        stored.append("candles")

    with pytest.raises(SystemExit):  # Tk lets it through, so the program ends
        run_import(oracle, monkeypatch, download)
    assert stored == []


def test_update_ui_shows_each_interval(oracle):
    oracle.dsh.dataBase.execute("UPDATE rawData_1h_meta_s SET lastUpdateDate='20-12-2026 10:20', lastEndTime=1")
    oracle.UpdateUI()
    assert oracle.lb_lastUpdate[1].text == " Last Data Update : 20-12-2026 10:20 "
    assert [label.text for label in oracle.lb_rawCount] == [
        " Raw Data : 60 candles (60.0 days) ",
        " Raw Data : 60 candles (2.5 days) ",
        " Raw Data : 240 candles (2.5 days) ",
    ]
    assert oracle.lb_processedCount[2].text == " Processed Data : 0 candles (0.0 days) "


@pytest.fixture
def button_commands(oracle, monkeypatch):
    """Replaces the real widgets; after createUI it holds the command of each button by its text."""
    commands = {}

    class FakeWidget:
        def __init__(self, *args, text=None, command=None, **kwargs):
            commands[text] = command

        def __getattr__(self, name):
            return lambda *args, **kwargs: None

    for widget in ("CTk", "CTkButton", "CTkLabel", "CTkFrame", "CTkComboBox"):
        monkeypatch.setattr(oracle.uih.ctk, widget, FakeWidget)
    return commands


def test_add_raw_data_button_does_not_trigger_the_clearing_import(oracle, button_commands):
    oracle.uih.createUI("clear", "process", "add", *[None] * 6)
    assert button_commands["Add Raw Data"] == "add"
    assert button_commands["Clear and Import Raw Data"] == "clear"


def test_error_in_a_button_is_shown_in_the_window(oracle, button_commands, monkeypatch, capsys):
    shown = []
    monkeypatch.setattr(messagebox, "showerror", lambda title, message: shown.append(message))
    root = oracle.uih.createUI(*[None] * 9)[0]
    error = ConnectionError("no network")
    root.report_callback_exception(ConnectionError, error, None)  # what Tk calls when a button raises
    assert shown == ["ConnectionError: no network"]
    assert "no network" in capsys.readouterr().err  # the console still gets it


def test_processing_pairs_1h_and_15m_candles_by_time(oracle):
    # "Add Raw Data" with one interval selected leaves 1h and 15m with different first and last candles
    hour = 3_600_000
    later = [row[:-1] + [row[-1] + 4 * hour] for row in make_candles(59, hour, 2)]  # hours 4 to 62
    oracle.dsh.DeleteLibrary_SQL("rawData_1h_s")
    oracle.dsh.AddData2DArray_SQL("rawData_1h_s", later)  # the 15m candles cover hours 0 to 59
    oracle.ProcessAllData()
    empty = [row[0] is None for row in oracle.dsh.GetDataArray_SQL_AllCols("nestedVertexComputation_1h_15min_s")]
    # the first hour has no previous candle, so it is not checked
    assert empty[1:] == [False] * 55 + [True] * 3


def test_process_all_data_fills_every_table(oracle):
    oracle.ProcessAllData()
    for interval, count in (("1d", 60), ("1h", 60), ("15m", 240)):
        for table in ("proc_Ord0_Data", "proc_Ord1_Data", "secondOrderDelta", "operatorAnalysis"):
            assert len(oracle.dsh.GetDataArray_SQL_AllCols(f"{table}_{interval}_s")) == count
    assert len(oracle.dsh.GetDataArray_SQL_AllCols("nestedVertexComputation_1h_15min_s")) == 60


@pytest.mark.parametrize("imported", [[], ["1d"], ["1h"], ["15m"]])
def test_processing_skips_the_intervals_without_candles(oracle, imported):
    # "Add Raw Data" can import a single interval
    for interval in ("1d", "1h", "15m"):
        if interval not in imported:
            oracle.dsh.DeleteLibrary_SQL(f"rawData_{interval}_s")
    oracle.ProcessAllData()
    for interval in ("1d", "1h", "15m"):
        candles = len(oracle.dsh.GetDataArray_SQL_AllCols(f"rawData_{interval}_s"))
        for table in ("proc_Ord0_Data", "proc_Ord1_Data", "secondOrderDelta", "operatorAnalysis"):
            assert len(oracle.dsh.GetDataArray_SQL_AllCols(f"{table}_{interval}_s")) == candles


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
