import gc
import os
import re
import sqlite3
import subprocess
import sys
import threading
import time
import tkinter
from contextlib import closing
from datetime import datetime, timezone
from tkinter import messagebox
from zoneinfo import ZoneInfo

import matplotlib.pyplot as plt
import numpy as np
import pytest

from conftest import make_candles


@pytest.fixture(autouse=True)
def no_real_boxes(monkeypatch):
    """A real box would wait for a click, and the tests would never end."""
    def unexpected(title, message, **options):
        pytest.fail(f"unexpected box: {message}")

    monkeypatch.setattr(messagebox, "askyesno", unexpected)
    monkeypatch.setattr(messagebox, "showerror", unexpected)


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


@pytest.mark.parametrize("amount, days", [("50 days", 50), ("1000 days", 1000), ("200", 200), (" 7 days", 7), ("1 day", 1)])
def test_days_can_be_chosen_or_typed(oracle, monkeypatch, amount, days):
    calls = record_calls(monkeypatch, oracle, "UpdateRawData", amount)
    oracle.AddData()
    assert calls == [(days, ["1d", "1h", "15m"], True)]


@pytest.mark.parametrize("amount", ["", "abc", "0", "-5 days", "1.5 days"])
def test_typed_text_that_is_not_a_number_of_days_is_explained(oracle, monkeypatch, amount):
    calls = record_calls(monkeypatch, oracle, "ImportRawData", amount)
    with pytest.raises(ValueError, match="number of days"):
        oracle.ImportAllData()
    assert calls == []


def test_import_all_data_leaves_deletion_to_the_import(oracle, monkeypatch):
    calls = record_calls(monkeypatch, oracle, "ImportRawData", "1000 days", "1h")  # the interval is only for the other buttons
    oracle.ImportAllData()
    assert calls == [(1000, ["1d", "1h", "15m"], True)]
    assert len(oracle.dsh.GetDataArray_SQL_AllCols("rawData_1d_s")) == 60


@pytest.mark.parametrize("amount, answer, asks, imports", [
    ("50 days", False, True, False),
    ("50 days", True, True, True),
    ("60 days", False, False, True),  # as many as the stored ones, nothing is lost
])
def test_replacing_the_candles_by_fewer_days_asks_first(oracle, monkeypatch, amount, answer, asks, imports):
    questions = []

    def ask(title, question, **options):
        assert options["default"] == "no"  # Enter by mistake keeps the candles
        questions.append(question)
        return answer

    monkeypatch.setattr(messagebox, "askyesno", ask)
    calls = record_calls(monkeypatch, oracle, "ImportRawData", amount)
    oracle.ImportAllData()
    assert questions == ["This replaces the 60 days of candles that are stored by the last 50 days. Continue?"] * asks
    assert len(calls) == imports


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


def test_window_closes_as_usual_after_a_job(oracle, monkeypatch):
    run_import(oracle, monkeypatch, lambda: None)
    assert oracle.rootUI.on_close == oracle.CloseWindow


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


def test_window_answers_while_binance_does_not(oracle, monkeypatch):
    answered = threading.Event()

    def slow_request(*args):
        assert answered.wait(20), "the window waited for the answer"
        return args

    def update():
        oracle.rootUI.updates += 1
        if oracle.rootUI.updates == 3:
            answered.set()

    monkeypatch.setattr(oracle.dsh, "GetBinance", slow_request)
    monkeypatch.setattr(oracle.rootUI, "update", update)
    answers = []
    run_import(oracle, monkeypatch, lambda: answers.append(oracle.dsh.GetBinance("/time", None, True)))
    assert answers == [("/time", None, True)]
    assert oracle.dsh.GetBinance is slow_request  # only during the import


def test_closing_the_window_does_not_wait_for_binance(oracle, monkeypatch):
    closed, requests = threading.Event(), []

    def slow_request(*args):
        requests.append(threading.current_thread())
        closed.wait(20)

    monkeypatch.setattr(oracle.dsh, "GetBinance", slow_request)
    oracle.rootUI.close_clicked = True
    start = time.monotonic()
    with pytest.raises(SystemExit):
        run_import(oracle, monkeypatch, lambda: oracle.dsh.GetBinance("/time", None, True))
    assert time.monotonic() - start < 10
    assert [thread.daemon for thread in requests] == [True]  # any other thread would keep the program running without a window
    closed.set()


def test_failed_request_reaches_the_import_as_before(oracle, monkeypatch):
    def fail(*args):
        raise oracle.dsh.req.HTTPError("418 banned")

    monkeypatch.setattr(oracle.dsh, "GetBinance", fail)
    with pytest.raises(oracle.dsh.req.HTTPError, match="418"):
        run_import(oracle, monkeypatch, lambda: oracle.dsh.GetBinance("/time", None, True))
    assert oracle.dsh.GetBinance is fail


def store_three_days(oracle):
    oracle.dsh.DeleteLibrary_SQL("rawData_15m_s")
    oracle.dsh.AddData2DArray_SQL("rawData_15m_s", make_candles(3 * 96, 900_000, 3))


def test_processing_shows_progress_with_the_buttons_disabled(oracle, monkeypatch):
    store_three_days(oracle)
    seen = []
    monkeypatch.setattr(oracle.rootUI, "update", lambda: seen.append((oracle.lb_processedCount[2].text, button_states(oracle))))
    oracle.ProcessAllData()
    texts = [text for text, _ in seen]
    assert " Processing : indicators " in texts
    assert " Processing : topology 1 of 1 " in texts
    assert all(states == ["disabled", "disabled"] for _, states in seen)
    assert button_states(oracle) == ["normal", "normal"]
    assert oracle.lb_processedCount[2].text == " Processed Data : 288 candles (3.0 days) "


def test_window_answers_between_the_slow_steps_of_the_processing(oracle, monkeypatch):
    events = []

    def record(target, name):
        step = getattr(target, name)
        monkeypatch.setattr(target, name, lambda *args: events.append(name) or step(*args))

    for name in ("FirstOrderIndicators", "operatorAnalysis"):
        record(oracle.dpm, name)
    for name in ("ProcessNestedVertex", "ProcessTopology"):
        record(oracle, name)
    for interval, step in oracle.ZERO_ORDER_INDICATORS.items():
        monkeypatch.setitem(oracle.ZERO_ORDER_INDICATORS, interval,
                            lambda rawData, step=step: events.append("ZeroOrderIndicators") or step(rawData))
    monkeypatch.setattr(oracle.rootUI, "update", lambda: events.append("update"))
    oracle.ProcessAllData()
    slow = [event for event in events if event != "update"]
    assert len(slow) == 3 * 3 + 2
    assert [(a, b) for a, b in zip(events, events[1:]) if "update" not in (a, b)] == []


@pytest.mark.parametrize("step", ["zero order", "FirstOrderIndicators", "secondOrderDelta", "operatorAnalysis", "nestedVertexComputation_1h_to_15m"])
def test_window_answers_during_each_calculation(oracle, monkeypatch, step):
    calculate = oracle.ZERO_ORDER_INDICATORS["1h"] if step == "zero order" else getattr(oracle.dpm, step)
    answered = threading.Event()

    def slow(*args):
        answered.clear()
        assert answered.wait(20), "the window waited for the calculation"
        return calculate(*args)

    if step == "zero order":
        monkeypatch.setitem(oracle.ZERO_ORDER_INDICATORS, "1h", slow)
    else:
        monkeypatch.setattr(oracle.dpm, step, slow)
    monkeypatch.setattr(oracle.rootUI, "update", answered.set)
    oracle.ProcessAllData()
    assert len(oracle.dsh.GetDataArray_SQL_AllCols("operatorAnalysis_1h_s")) == 60


@pytest.mark.parametrize("job", ["ProcessAllData", "PredictCandle"])
def test_window_answers_between_the_parts_of_a_table(oracle, monkeypatch, job):
    """Years of candles take seconds to read or to store."""
    if job == "PredictCandle":
        monkeypatch.setattr(oracle.nnm, "PredictNextCandle", lambda name: oracle.nnm.LoadRangeTable("15m") is None or {"DHL": 101, "DP": 100})
    answers = []

    def record(name, rows):
        step = getattr(oracle.dsh, name)

        def recorded(*args):
            before = oracle.rootUI.updates
            result = step(*args)
            answers.append((name, len(rows(args, result)), oracle.rootUI.updates - before))
            return result

        monkeypatch.setattr(oracle.dsh, name, recorded)

    oracle.ProcessAllData()
    monkeypatch.setattr(oracle.dsh, "ROWS_AT_ONCE", 50)
    record("ReadRows", lambda args, result: result)
    record("InsertRows", lambda args, result: args[1])
    getattr(oracle, job)()
    large = [(name, updates) for name, rows, updates in answers if rows == 240]
    assert {name for name, _ in large} == ({"ReadRows", "InsertRows"} if job == "ProcessAllData" else {"ReadRows"})
    assert {updates for _, updates in large} == {4}


def test_closing_the_window_while_a_table_is_stored_leaves_it_empty(oracle, monkeypatch):
    before = oracle.dsh.onRows
    monkeypatch.setattr(oracle.dsh, "ROWS_AT_ONCE", 50)
    stored = []

    def close_in_the_middle():
        if oracle.dsh.dataBase.in_transaction:
            stored.append(oracle.dsh.dataBase.execute("SELECT COUNT(*) FROM proc_Ord0_Data_1d_s").fetchone()[0])
            oracle.rootUI.on_close()

    monkeypatch.setattr(oracle.rootUI, "update", close_in_the_middle)
    with pytest.raises(SystemExit):
        oracle.ProcessAllData()
    assert stored == [50]  # of 60
    assert oracle.dsh.GetDataArray_SQL_AllCols("proc_Ord0_Data_1d_s") == []
    assert oracle.dsh.onRows is before
    assert button_states(oracle) == ["normal", "normal"]


def test_window_answers_between_the_tables_that_are_cleared(oracle, monkeypatch):
    events = []
    clear = oracle.dsh.DeleteLibrary_SQL
    monkeypatch.setattr(oracle.dsh, "DeleteLibrary_SQL", lambda table: events.append(table) or clear(table))
    monkeypatch.setattr(oracle.rootUI, "update", lambda: events.append("update"))
    oracle.ProcessAllData()
    tables = 3 * 4 + 1 + len(oracle.tpm.PERIODS)
    assert events[1:2 * tables:2] == ["update"] * tables and "update" not in events[:2 * tables:2]


def test_failed_processing_leaves_the_window_usable(oracle, monkeypatch):
    def fail(rawData):
        raise ArithmeticError("bad candle")

    monkeypatch.setitem(oracle.ZERO_ORDER_INDICATORS, "1h", fail)
    with pytest.raises(ArithmeticError):
        oracle.ProcessAllData()
    assert button_states(oracle) == ["normal", "normal"]
    assert "Processing" not in "".join(label.text for label in oracle.lb_processedCount)


def test_closing_the_window_stops_the_processing(oracle):
    oracle.rootUI.close_clicked = True
    with pytest.raises(SystemExit):
        oracle.ProcessAllData()
    # nothing half done looks complete: the next prediction asks for the processing again
    assert len(oracle.dsh.GetDataArray_SQL_AllCols("proc_Ord0_Data_15m_s")) == 0


def test_closing_during_the_topology_does_not_keep_the_old_distances(oracle, monkeypatch):
    store_three_days(oracle)
    oracle.ProcessAllData()
    assert len(oracle.dsh.GetDataArray_SQL_AllCols("persistenceDistance_1d")) == 1
    assert oracle.dsh.GetDataArray_SQL("meta_PDD_1d", "dataCount") == [(1,)]

    def close_at_the_topology():
        if "topology" in oracle.lb_processedCount[2].text:
            oracle.rootUI.on_close()

    monkeypatch.setattr(oracle.rootUI, "update", close_at_the_topology)
    with pytest.raises(SystemExit):
        oracle.ProcessAllData()
    assert oracle.dsh.GetDataArray_SQL_AllCols("persistenceDistance_1d") == []
    assert oracle.dsh.GetDataArray_SQL("meta_PDD_1d", "dataCount") == [(0,)]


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

        def winfo_screenwidth(self):
            return 1920

        def __getattr__(self, name):
            return lambda *args, **kwargs: None

    for widget in ("CTk", "CTkButton", "CTkLabel", "CTkFrame", "CTkComboBox", "CTkCheckBox"):
        monkeypatch.setattr(oracle.uih.ctk, widget, FakeWidget)
    return commands


def test_add_raw_data_button_does_not_trigger_the_clearing_import(oracle, button_commands):
    oracle.uih.createUI("clear", "process", "add", *[None] * 9)
    assert button_commands["Add Raw Data"] == "add"
    assert button_commands["Clear and Import Raw Data"] == "clear"


def test_print_meta_data_button_has_its_name_once(oracle, button_commands):
    oracle.uih.createUI(*[None] * 3, "meta", *[None] * 8)
    assert button_commands["Print Meta Data"] == "meta"


def test_window_has_a_button_and_a_place_for_each_prediction(oracle, button_commands):
    labels = oracle.uih.createUI(*[None] * 9, "predict", "update and predict", None)[-1]
    assert button_commands["Predict Next Candle"] == "predict"
    assert button_commands["Update and Predict"] == "update and predict"
    assert {interval: len(lines) for interval, lines in labels.items()} == {"1d": 3, "1h": 5, "15m": 3}  # 1h has a note below the frame


@pytest.mark.parametrize("screen_width, expected", [(1920, []), (1440, []), (1080, [0.75, 0.75])])
def test_window_shrinks_to_fit_a_small_screen(oracle, button_commands, monkeypatch, screen_width, expected):
    scales = []
    monkeypatch.setattr(oracle.uih.ctk.CTk, "winfo_screenwidth", lambda root: screen_width)
    monkeypatch.setattr(oracle.uih.ctk, "set_window_scaling", scales.append)
    monkeypatch.setattr(oracle.uih.ctk, "set_widget_scaling", scales.append)
    oracle.uih.createUI(*[None] * 12)
    assert scales == expected


@pytest.mark.parametrize("chosen, run_name, expected", [(None, "__main__", "1"), ("4", "__main__", "4"), (None, "imported", "None")])
def test_the_window_does_not_reserve_memory_for_threads_that_do_not_help(oracle, tmp_path, chosen, run_name, expected):
    code = """if True:
        import os, runpy, sys
        class Numpy:  # it reads the number of threads when it is loaded
            def find_spec(self, name, *_):
                if name == "numpy":
                    print(os.environ.get("OPENBLAS_NUM_THREADS"))
                    sys.stdout.flush()
                    os._exit(0)
        sys.meta_path.insert(0, Numpy())
        runpy.run_path(sys.argv[1], run_name=sys.argv[2])"""
    env = {name: value for name, value in os.environ.items() if name != "OPENBLAS_NUM_THREADS"}
    env.update(PYTHONPATH=os.path.dirname(oracle.__file__), **({"OPENBLAS_NUM_THREADS": chosen} if chosen else {}))
    run = subprocess.run([sys.executable, "-c", code, oracle.__file__, run_name], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert run.stdout.split()[-1:] == [expected], run.stderr


def test_a_closed_chart_does_not_end_the_program_during_a_job(oracle, tmp_path):
    code = """if True:
        import runpy, sys, tkinter, weakref
        import uiHandler

        class Chart:  # what matplotlib leaves of a closed one: its own Tcl, that only this thread can free, in a reference cycle
            def __init__(self):
                self.tcl, self.itself = tkinter.Tcl(), self

        def mainloop(root):
            root.withdraw()
            program = sys._getframe(1).f_globals
            closed = weakref.ref(Chart())
            program["InBackground"](lambda: [[x] for x in range(200000)], root.update)()  # so many objects start the garbage collector
            assert closed() is not None
            program["CollectGarbage"]()
            print("freed" if closed() is None else "kept")
            root.destroy()

        uiHandler.ctk.CTk.mainloop = mainloop
        runpy.run_path(sys.argv[1], run_name="__main__")"""
    env = {**os.environ, "PYTHONPATH": os.path.dirname(oracle.__file__)}
    run = subprocess.run([sys.executable, "-c", code, oracle.__file__], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert (run.returncode, run.stdout.split()[-1:]) == (0, ["freed"]), run.stderr


def test_closing_the_window_with_a_chart_open_writes_no_errors(oracle, tmp_path):
    code = """if True:
        import runpy, sys, time, tkinter
        import uiHandler

        def mainloop(root):
            root.withdraw()
            chart = tkinter.Tcl()  # a chart has its own too, that goes on without the main window
            root.tk.call(root.protocol("WM_DELETE_WINDOW"))  # what a click on the X does
            end = time.monotonic() + 0.5
            while time.monotonic() < end:
                chart.eval("update")
            print("closed")

        uiHandler.ctk.CTk.mainloop = mainloop
        runpy.run_path(sys.argv[1], run_name="__main__")"""
    env = {**os.environ, "PYTHONPATH": os.path.dirname(oracle.__file__)}
    run = subprocess.run([sys.executable, "-c", code, oracle.__file__], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert (run.returncode, run.stdout.split()[-1:]) == (0, ["closed"]), run.stderr
    assert "invalid command name" not in run.stderr


@pytest.fixture
def program(oracle, monkeypatch, capsys):
    """The names of the program after it ran as a script, with its real window, which is never shown."""
    monkeypatch.undo()  # the real buttons
    monkeypatch.setattr(oracle.uih.ctk.CTk, "mainloop", lambda root: None)
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")  # the program can change it, only until the end of the test
    monkeypatch.setattr(os, "getcwd", lambda: "C:/\u65e5\u672c")
    with open(oracle.__file__, encoding="utf-8") as file:
        code = compile(file.read(), oracle.__file__, "exec")
    for attempt in range(5):
        names = {"__name__": "__main__", "__file__": oracle.__file__}
        try:
            exec(code, names)
            break
        except tkinter.TclError as error:  # on Windows, Tcl sometimes fails to read its own files
            if attempt == 4 or "usable" not in str(error):
                raise
            time.sleep(1)
    assert capsys.readouterr().out.isascii()  # other letters, as in the name of a folder, can not always be written to a file
    yield names
    names["rootUI"].destroy()
    gc.enable()  # the program turns it off


def test_the_program_starts_and_works_with_its_real_window(program, oracle):  # one test, because a second window can fail to open
    def texts(labels):
        return [label.cget("text") for label in labels]

    assert texts(program["lb_rawCount"]) == [
        " Raw Data : 60 candles (60.0 days) ", " Raw Data : 60 candles (2.5 days) ", " Raw Data : 240 candles (2.5 days) "]
    assert [texts(program["lb_prediction"][interval]) for interval in ("1h", "15m", "1d")] == [
        NO_PREDICTION, NO_PREDICTION[:3], [" From : --- ", " Range : --- ", " Price : --- "]]
    assert program["check_KeepUpdated"].cget("text") == "Keep predictions updated"
    assert program["check_KeepUpdated"].get() == 0  # only who asks for it has a program that downloads by itself
    assert program["dropdown_TimeInterval"].get() == "all"
    assert program["dropdown_TimeInterval"].cget("state") == "readonly"  # an interval typed by hand would not exist
    assert program["SelectedDays"]() == 50

    root = program["rootUI"]
    assert root.title() == "Market Oracle"
    size = [int(x) for x in re.match(r"(\d+)x(\d+)", root.geometry()).groups()]
    assert size == pytest.approx([1440, 720], abs=2)  # a small screen scales it
    assert root.geometry().endswith("+0+0")  # where all of it fits
    assert [bool(x) for x in root.tk.splitlist(root.tk.call("wm", "resizable", root))] == [False, False]
    for parent, width, height in [(root, *size)] + [(frame, 272, 120) for frame in root.winfo_children()
                                                    if type(frame) is oracle.uih.ctk.CTkFrame]:
        children = [widget for widget in parent.winfo_children() if isinstance(widget, oracle.uih.ctk.CTkBaseClass)]
        positions = set()
        for widget in children:  # all of them can be seen, none is on top of another
            place = widget.place_info()
            assert place, widget.cget("text")
            x, y = float(place["relx"]) * width, float(place["rely"]) * height
            assert 0 <= x and x + widget.cget("width") <= width and 0 <= y and y + widget.cget("height") <= height
            positions.add((x, y))
        assert len(positions) == len(children) > 1

    def box(widget):  # the text of a label can need more than the width that was asked for
        scale, place = oracle.uih.ctk.ScalingTracker.get_widget_scaling(widget), widget.place_info()
        return (float(place["relx"]) * 1440, float(place["rely"]) * 720,
                max(widget.cget("width"), widget.winfo_reqwidth() / scale), max(widget.cget("height"), widget.winfo_reqheight() / scale))

    program["lb_updateFailed"].configure(text="failed at 00:00, see the terminal")
    program["lb_prediction"]["1h"][4].configure(text="simpler model used, see the terminal")
    program["lb_news"].configure(text=program["NewsText"](next(iter(program["newsNames"])) - 60))
    for interval in ("1h", "15m", "1d"):  # the longest texts
        program["ShowPrediction"](interval, 1_767_571_200_000, program["RangeText"](112.34), "123456 to 134567 (80%) from 17:43", "+12.34 % (not reliable)")
    root.update_idletasks()  # the labels get the size of the new texts
    assert box(program["lb_news"])[0] + box(program["lb_news"])[2] < 1400  # all of it can be read, also where the letters are a little wider
    for interval, note in (("1h", 1), ("15m", 0), ("1d", 0)):  # the lines of a frame fit in it and do not cover each other
        lines = program["lb_prediction"][interval][:5 - 1 if note else None]
        scale = oracle.uih.ctk.ScalingTracker.get_widget_scaling(lines[0])
        assert all(line.winfo_reqwidth() / scale <= 272 for line in lines), [line.cget("text") for line in lines]
        tops = [float(line.place_info()["rely"]) * 120 for line in lines]
        assert all(below - above >= lines[0].cget("height") for above, below in zip(tops, tops[1:]))
    program["ClearPredictions"]()
    program["lb_prediction"]["1h"][4].configure(text="simpler model used, see the terminal")
    written, controls = [[widget for widget in root.winfo_children() if type(widget) in types] for types in (
        [oracle.uih.ctk.CTkLabel], [oracle.uih.ctk.CTkButton, oracle.uih.ctk.CTkComboBox, oracle.uih.ctk.CTkCheckBox])]
    for control in controls:  # no text next to a button is under it
        x, y, w, h = box(control)
        for label in written:
            x2, y2, w2, h2 = box(label)
            assert x2 + w2 <= x or x + w <= x2 or y2 + h2 <= y or y + h <= y2, (control.cget("command"), label.cget("text"))
    for label in (program["lb_updateFailed"], program["lb_prediction"]["1h"][4], program["lb_news"]):
        label.configure(text="")

    def column(widget):
        return widget.place_info()["relx"]

    titles = {widget.cget("text").strip(): column(widget) for widget in program["rootUI"].winfo_children()
              if isinstance(widget, oracle.uih.ctk.CTkLabel)}
    for position, title in enumerate(("1d data", "1h data", "15-min data")):  # each number is below the title of its interval
        for labels in ("lb_lastUpdate", "lb_rawCount", "lb_processedCount"):
            assert column(program[labels][position].master) == titles[title]
    for interval, title in (("15m", "next 15m candle"), ("1h", "next 1h candle"), ("1d", "next 24 hours")):
        assert column(program["lb_prediction"][interval][0].master) == titles[title]
    assert column(program["lb_news"]) == titles["next 15m candle"]  # below the predictions
    assert column(program["lb_updateFailed"]) == column(program["check_KeepUpdated"])  # below the option

    captions = texts(widget for widget in program["rootUI"].winfo_children() if isinstance(widget, oracle.uih.ctk.CTkLabel))
    assert "interval to add or print" in captions and "days to download" in captions
    planned = [str(program["rootUI"].tk.call("after", "info", job))
               for job in program["rootUI"].tk.splitlist(program["rootUI"].tk.call("after", "info"))]
    assert all(any(name in job for job in planned) for name in ("KeepCandlesCurrent", "CollectGarbage", "LoadPackagesEarly"))

    buttons = {widget.cget("text").strip(): widget for widget in program["rootUI"].winfo_children()
               if isinstance(widget, oracle.uih.ctk.CTkButton)}
    assert {text: button.cget("command").__name__ for text, button in buttons.items()} == {
        "Clear and Import Raw Data": "ImportAllData",
        "Clear and Process Raw Data": "ProcessAllData",
        "Add Raw Data": "AddData",
        "Predict Next Candle": "PredictCandle",
        "Update and Predict": "UpdateAndPredict",
        "Past Predictions": "ShowPastPredictions",
        "Print Meta Data": "PrintMetaData",
        "Print Raw Data": "PrintRawData",
        "Print Processed Data": "PrintProcData",
        "Debug 1": "DebugFunc_1",
        "Debug 2": "DebugFunc_2",
        "Debug 3": "DebugFunc_3",
    }
    usual = buttons["Debug 1"].cget("fg_color")
    assert [text for text, button in buttons.items() if button.cget("fg_color") != usual] == ["Update and Predict"]  # the one to press first

    states = []
    program["rootUI"].update = lambda: states.append({button.cget("state") for button in buttons.values()})  # the real one shows the window
    buttons["Clear and Process Raw Data"].invoke()
    assert states and all(state == {"disabled"} for state in states)
    assert {button.cget("state") for button in buttons.values()} == {"normal"}
    assert texts(program["lb_processedCount"])[2] == " Processed Data : 240 candles (2.5 days) "


def prediction_texts(oracle, interval="1h"):
    return [label.text for label in oracle.lb_prediction[interval]]


HOUR = 3_600_000
RANGE_TEXT = r" Range : \d+\.\d\d % \(80% : \d+\.\d\d to \d+\.\d\d\) "
NO_PREDICTION = [" Candle : --- ", " Range : --- ", " Price : --- ", " Price change : --- ", ""]


def assert_no_prediction(oracle):
    assert prediction_texts(oracle) == NO_PREDICTION
    assert prediction_texts(oracle, "15m") == NO_PREDICTION[:3]
    assert prediction_texts(oracle, "1d") == [" From : --- ", " Range : --- ", " Price : --- "]


def store_candles(oracle, interval, step, last_open, count):
    first = last_open - (count - 1) * step
    candles = [row[:-1] + [first + row[-1]] for row in make_candles(count, step, 2)]
    oracle.dsh.DeleteLibrary_SQL(f"rawData_{interval}_s")
    oracle.dsh.AddData2DArray_SQL(f"rawData_{interval}_s", candles)


def store_1h_candles(oracle, last_open, count=200):
    store_candles(oracle, "1h", HOUR, last_open, count)


def fake_predictions(oracle, monkeypatch, candle_range, price, range_15m=100.5):
    values = {"DHL_1h_Q": {"DHL": candle_range}, "DP_1h": {"DP": price}, "DHL_15m_V": {"DHL": range_15m}}
    monkeypatch.setattr(oracle.nnm, "PredictNextCandle", values.__getitem__)
    monkeypatch.setattr(oracle.nnm, "PredictNextDay", lambda: 103.456)


def set_last_close(oracle, interval, price):  # as text, as Binance sends it
    table = f"rawData_{interval}_s"
    oracle.dsh.cursor.execute(f"UPDATE {table} SET close = ? WHERE openTime = (SELECT MAX(openTime) FROM {table})", [price])


def test_prediction_is_shown_as_percentages_and_prices(oracle, monkeypatch):
    store_1h_candles(oracle, 1_767_571_200_000)  # 05/01/2026 00:00 UTC
    set_last_close(oracle, "1h", "50000.00")
    set_last_close(oracle, "15m", "9990.50")
    fake_predictions(oracle, monkeypatch, 101.25, 99.951, 100.5)
    oracle.PredictCandle()
    assert prediction_texts(oracle) == [
        " Candle : 2026-01-05 01:00 UTC (closed) ",
        " Range : 1.25 % (80% : 0.69 to 2.38) ",
        " Price : 49261 to 50750 (80%) ",  # 1.2 times the range above and below the last close: 50000 / 1.015 and 50000 * 1.015
        " Price change : -0.05 % (not reliable) ",
        "",
    ]
    # the 240 candles of 15 minutes start at 01/01/1970
    assert prediction_texts(oracle, "15m") == [
        " Candle : 1970-01-03 12:00 UTC (closed) ", " Range : 0.50 % (80% : 0.28 to 0.95) ", " Price : 9931 to 10050 (80%) "]
    # the next 24 hours start with the next candle of 1 hour
    assert prediction_texts(oracle, "1d") == [
        " From : 2026-01-05 01:00 UTC (closed) ", " Range : 3.46 % (80% : 1.90 to 6.57) ", " Price : 48009 to 52074 (80%) "]


def test_range_of_a_running_hour_starts_at_what_already_happened(oracle, monkeypatch):
    last_open = 1_767_571_200_000  # 05/01/2026 00:00 UTC
    store_1h_candles(oracle, last_open)
    fake_predictions(oracle, monkeypatch, 101, 100, 100.456)
    quarters = [["1", "101", "100", "101", "1", 1, "1", last_open + HOUR + i * HOUR // 4] for i in range(2)]  # 1 % in half an hour, at the top
    oracle.dsh.DeleteLibrary_SQL("rawData_15m_s")
    oracle.dsh.AddData2DArray_SQL("rawData_15m_s", quarters)
    oracle.PredictCandle()
    assert prediction_texts(oracle)[:2] == [" Candle : 2026-01-05 01:00 UTC (closed) ", " Range : 1.30 % (80% : 1.00 to 1.67) "]
    assert prediction_texts(oracle, "15m")[1] == " Range : 0.46 % (80% : 0.25 to 0.87) "  # nothing is known about these two yet
    assert prediction_texts(oracle, "1d")[1] == " Range : 3.46 % (80% : 1.90 to 6.57) "


def test_prices_of_a_running_hour_follow_from_the_last_one(oracle, monkeypatch):
    """And from what is left of the time: 0.7 of the predicted range and 0.3 of the one that the hour is showing, as if it kept that pace."""
    last_open = 1_767_571_200_000
    store_1h_candles(oracle, last_open)
    set_last_close(oracle, "1h", "50400.00")
    fake_predictions(oracle, monkeypatch, 101, 100)
    quarters = [["1", high, low, "50500", "1", 1, "1", last_open + HOUR + i * HOUR // 4] for i, (high, low) in enumerate(
        [("50400", "50000"), ("50500", "50300")])]  # 1 % in half an hour, at the top: 1.2 * ( 0.7 * 1 + 0.3 * 1 / root of 0.5 ) * root of 0.5 = 0.954 %
    oracle.dsh.DeleteLibrary_SQL("rawData_15m_s")
    oracle.dsh.AddData2DArray_SQL("rawData_15m_s", quarters)
    oracle.PredictCandle()
    assert prediction_texts(oracle)[1:3] == [" Range : 1.30 % (80% : 1.00 to 1.67) ", " Price : 50023 to 50982 (80%) from 01:30 "]  # 50500 / 1.00954 , 50500 * 1.00954


def test_prices_of_an_hour_that_is_over_are_the_ones_it_had(oracle, monkeypatch):
    last_open = 1_767_571_200_000
    store_1h_candles(oracle, last_open)
    fake_predictions(oracle, monkeypatch, 101, 100)
    quarters = [["1", "50500", "50000", "50300", "1", 1, "1", last_open + HOUR + i * HOUR // 4] for i in range(4)]
    oracle.dsh.DeleteLibrary_SQL("rawData_15m_s")
    oracle.dsh.AddData2DArray_SQL("rawData_15m_s", quarters)
    oracle.PredictCandle()
    assert prediction_texts(oracle)[2] == " Price : 50000 to 50500 (80%) "


@pytest.mark.parametrize("quarters, expected", [
    (0, "50500 to 50500 (80%)"),
    (2, "50319 to 50682 (80%) from 01:30"),  # only what it already moved: 1.2 * 0.3 * 1 %
])
def test_predicted_range_below_zero_counts_as_none_in_the_prices(oracle, monkeypatch, quarters, expected):
    last_open = 1_767_571_200_000
    store_1h_candles(oracle, last_open)
    set_last_close(oracle, "1h", "50500")
    fake_predictions(oracle, monkeypatch, 99.5, 100)
    if quarters:
        oracle.dsh.DeleteLibrary_SQL("rawData_15m_s")
        oracle.dsh.AddData2DArray_SQL("rawData_15m_s", [
            ["1", "50500", "50000", "50500", "1", 1, "1", last_open + HOUR + i * HOUR // 4] for i in range(quarters)])
    oracle.PredictCandle()
    assert prediction_texts(oracle)[2] == f" Price : {expected} "


@pytest.mark.parametrize("high, low, close, expected", [
    ("50500", "50300", "50400", "48393 to 52490 (80%)"),  # 1.2 times the range of 3.456 % from the last close
    ("50500", "48000", "50400", "48000 to 52490 (80%)"),  # already lower
    ("53000", "50300", "50400", "48393 to 53000 (80%)"),  # already higher
    ("50500", "49000", "49100", "47145 to 51136 (80%)"),  # the close before the hour is already far away
])
def test_prices_of_the_next_24_hours_hold_what_already_happened(oracle, monkeypatch, high, low, close, expected):
    last_open = 1_767_571_200_000
    store_1h_candles(oracle, last_open)
    set_last_close(oracle, "1h", "50400")
    fake_predictions(oracle, monkeypatch, 101, 100)
    oracle.dsh.DeleteLibrary_SQL("rawData_15m_s")
    oracle.dsh.AddData2DArray_SQL("rawData_15m_s", [["50400", high, low, close, "1", 1, "1", last_open + HOUR]])  # the first of the running hour
    oracle.PredictCandle()
    assert prediction_texts(oracle, "1d")[2] == f" Price : {expected} "
    if close == "50400":
        assert prediction_texts(oracle, "15m")[2] == " Price : 50099 to 50702 (80%) "  # that candle is before the next one of 15m


@pytest.mark.parametrize("high, expected", [
    ("103", "3.46 % (80% : 3.00 to 6.57)"),  # 3 % is more than the low limit of 1.90 %
    ("105", "5.00 % (80% : 5.00 to 9.50)"),  # more than the prediction too
])
def test_range_of_the_next_24_hours_is_not_below_what_already_happened(oracle, monkeypatch, high, expected):
    last_open = 1_767_571_200_000
    store_1h_candles(oracle, last_open)
    fake_predictions(oracle, monkeypatch, 101, 100)
    oracle.dsh.DeleteLibrary_SQL("rawData_15m_s")
    oracle.dsh.AddData2DArray_SQL("rawData_15m_s", [["100", high, "100", high, "1", 1, "1", last_open + HOUR]])  # the first of the running hour
    oracle.PredictCandle()
    assert prediction_texts(oracle, "1d")[1] == f" Range : {expected} "


def test_calm_next_24_hours_are_shown_as_predicted_when_no_hour_is_running(oracle, monkeypatch):
    fake_predictions(oracle, monkeypatch, 101, 100)
    monkeypatch.setattr(oracle.nnm, "PredictNextDay", lambda: 100.5)
    oracle.PredictCandle()
    assert prediction_texts(oracle, "1d")[1] == " Range : 0.50 % (80% : 0.28 to 0.95) "


def test_open_15m_candle_counts_in_the_three_predictions(oracle, monkeypatch):
    last_open = 1_767_571_200_000
    store_1h_candles(oracle, last_open)
    set_last_close(oracle, "1h", "50000")
    fake_predictions(oracle, monkeypatch, 102, 100, 101)
    store_candles(oracle, "15m", HOUR // 4, last_open + 3 * HOUR // 4, 10)
    monkeypatch.setattr(oracle.dsh, "runningCandle", (last_open + HOUR, 50500.0, 50000.0, 50500.0, 225_000))  # 1 %, at the top
    oracle.PredictCandle()
    assert prediction_texts(oracle, "15m")[1:] == [" Range : 1.43 % (80% : 1.00 to 1.95) ", " Price : 49827 to 51182 (80%) from 01:03 "]  # UTC , 3 minutes and 45 seconds after the start
    assert prediction_texts(oracle)[1] == " Range : 2.43 % (80% : 1.00 to 3.38) "
    assert prediction_texts(oracle)[2].endswith(" (80%) from 01:03 ")
    assert prediction_texts(oracle, "1d")[2] == " Price : 48489 to 52594 (80%) "  # from the last price, not from the last close


@pytest.mark.parametrize("minute", range(1, 15))
def test_prices_say_the_minute_from_which_they_count(oracle, monkeypatch, minute):
    last_open = 1_767_571_200_000
    store_1h_candles(oracle, last_open)
    fake_predictions(oracle, monkeypatch, 101, 100)
    store_candles(oracle, "15m", HOUR // 4, last_open + 5 * HOUR // 4, 10)  # until 01:30
    monkeypatch.setattr(oracle.dsh, "runningCandle", (last_open + 3 * HOUR // 2, 50500.0, 50000.0, 50500.0, minute * 60_000))
    oracle.PredictCandle()
    for interval in ("1h", "15m"):
        assert prediction_texts(oracle, interval)[2].endswith(f" (80%) from 01:{30 + minute} ")
    assert prediction_texts(oracle, "1d")[2].endswith(" (80%) ")


def test_import_reads_the_open_candle_after_the_stored_ones(oracle, monkeypatch):
    steps = []
    monkeypatch.setattr(oracle.dsh, "ReadRunningCandle", lambda: steps.append("open candle"))
    run_import(oracle, monkeypatch, lambda: steps.append("candles"))
    assert steps == ["candles", "open candle"]


def test_few_days_are_explained_also_when_the_hour_is_running(oracle, monkeypatch):
    last_open = 1_767_571_200_000
    store_1h_candles(oracle, last_open)
    fake_predictions(oracle, monkeypatch, 101, 100)
    monkeypatch.setattr(oracle.nnm, "PredictNextDay", lambda: None)
    oracle.dsh.AddData2DArray_SQL("rawData_15m_s", [["100", "101", "100", "101", "1", 1, "1", last_open + HOUR]])
    oracle.PredictCandle()
    assert prediction_texts(oracle, "1d")[1:] == [" Range : needs 7 days of candles ", " Price : --- "]


def test_next_24_hours_are_over_only_after_24_hours(oracle, monkeypatch):
    store_1h_candles(oracle, int(time.time() * 1000) // HOUR * HOUR - 23 * HOUR)
    fake_predictions(oracle, monkeypatch, 101, 100)
    oracle.PredictCandle()
    assert "closed" in prediction_texts(oracle)[0]
    assert "closed" not in prediction_texts(oracle, "1d")[0]


def test_candle_that_is_still_open_is_not_marked_as_closed(oracle, monkeypatch):
    store_1h_candles(oracle, int(time.time() * 1000) // HOUR * HOUR)
    fake_predictions(oracle, monkeypatch, 101, 100)
    oracle.PredictCandle()
    assert "closed" not in prediction_texts(oracle)[0]


def test_prediction_left_on_the_screen_is_marked_when_its_candle_closes(oracle, monkeypatch):
    clock = [1_767_571_200 + 3600 + 60]  # 05/01/2026 01:01 UTC, in seconds

    class Clock(oracle.datetime):
        def timestamp(self):
            return clock[0]

        @classmethod
        def now(cls):
            return cls(2026, 1, 5)

    monkeypatch.setattr(oracle, "datetime", Clock)
    store_1h_candles(oracle, 1_767_571_200_000)
    fake_predictions(oracle, monkeypatch, 101, 100)
    oracle.PredictCandle()
    before = prediction_texts(oracle)
    clock[0] += 3600 - 61
    oracle.ShowClosedCandles()
    assert prediction_texts(oracle) == before
    clock[0] += 1
    oracle.ShowClosedCandles()
    assert prediction_texts(oracle) == [" Candle : 2026-01-05 01:00 UTC (closed) "] + before[1:]
    assert "closed" not in prediction_texts(oracle, "1d")[0]


@pytest.mark.parametrize("error", [None, ModuleNotFoundError("No module named 'gudhi'")])
def test_the_packages_of_the_first_press_are_loaded_while_the_window_waits(oracle, monkeypatch, error):
    pressed, loaded, shown = threading.Event(), [], []

    def load():
        pressed.wait(60)
        loaded.append(threading.current_thread())
        if error:
            raise error  # only the press that needs them explains it, nobody asked for anything yet

    monkeypatch.setattr(oracle.tpm, "LoadPackages", load)
    monkeypatch.setattr(threading, "excepthook", shown.append)  # writes the errors of a thread in the console
    oracle.LoadPackagesEarly()
    assert loaded == []  # it does not wait for them
    thread, = (x for x in threading.enumerate() if x.name.endswith("(Load)"))
    assert thread.daemon  # nor does closing the window
    pressed.set()
    thread.join(60)
    assert loaded == [thread] and shown == []


def test_the_marks_are_kept_current_while_the_window_is_open(oracle, monkeypatch):
    store_1h_candles(oracle, 1_767_571_200_000)  # 05/01/2026 00:00 UTC, so the next one is over
    oracle.ShowPrediction("1h", 1_767_571_200_000 + HOUR)
    oracle.lb_prediction["1h"][0].text = "old"
    planned = []
    monkeypatch.setattr(oracle.rootUI, "after", lambda wait, function: planned.append((wait, function)), raising=False)
    oracle.KeepCandlesCurrent()
    assert prediction_texts(oracle)[0] == " Candle : 2026-01-05 01:00 UTC (closed) "
    assert planned == [(5000, oracle.KeepCandlesCurrent)]


def test_the_news_are_at_the_hours_when_the_us_publishes_them(oracle):
    in_new_york = [(name, datetime.fromtimestamp(time_, ZoneInfo("America/New_York"))) for time_, name in oracle.newsNames.items()]
    hours = {"US inflation figures": (8, 30), "US jobs figures": (8, 30), "Fed decision": (14, 0)}  # there, in winter and in summer
    assert {(name, when.hour, when.minute) for name, when in in_new_york} == {(name, *hour) for name, hour in hours.items()}
    assert list(oracle.newsNames) == sorted(oracle.newsNames)
    in_2027 = [(name, when) for name, when in in_new_york if when.year == 2027]
    months = {name: sorted(when.month for other, when in in_2027 if other == name) for name in hours}
    assert months["US inflation figures"] == months["US jobs figures"] == list(range(1, 13))
    assert len(months["Fed decision"]) == 7  # the eighth meeting of 2027 has no decision
    assert {(name, when.weekday()) for name, when in in_2027 if name != "US inflation figures"} == {("US jobs figures", 4), ("Fed decision", 2)}


@pytest.mark.parametrize("now, expected", [
    ("2027-06-08 17:59", ""),
    ("2027-06-08 18:00", "Fed decision at 18:00 UTC"),      # 24 hours before
    ("2027-06-09 17:00", "Fed decision at 18:00 UTC"),      # the next one is also less than 24 hours away
    ("2027-06-09 18:59", "Fed decision at 18:00 UTC"),      # the hour that has it is still open
    ("2027-06-09 19:00", "US inflation figures at 12:30 UTC"),
    ("2027-06-10 12:59", "US inflation figures at 12:30 UTC"),
    ("2027-06-10 13:00", ""),
    ("2027-12-31 23:59", ""),                               # after the last known one
])
def test_the_window_warns_of_the_news_of_the_next_24_hours(oracle, monkeypatch, now, expected):
    """The ranges of these candles are far above the predicted ones, the models do not know the calendar."""
    class Clock(oracle.datetime):
        @classmethod
        def now(cls):
            return datetime.fromisoformat(now).replace(tzinfo=timezone.utc)

    monkeypatch.setattr(oracle, "datetime", Clock)
    monkeypatch.setattr(oracle.rootUI, "after", lambda wait, function: None, raising=False)
    oracle.lb_news.text = "old"
    oracle.KeepCandlesCurrent()
    assert oracle.lb_news.text.split(" : ")[0].strip() == expected
    assert ("limits of that candle often fail" in oracle.lb_news.text) == bool(expected)


def test_the_window_says_that_it_does_not_know_the_news_of_a_new_year(oracle):
    """Without the warning somebody could believe that there are no news."""
    last = datetime.fromtimestamp(max(oracle.newsNames), timezone.utc).year
    assert oracle.NewsText(datetime(last, 12, 31, 23, 59, tzinfo=timezone.utc).timestamp()) == ""
    assert f"US news of {last + 1}" in oracle.NewsText(datetime(last + 1, 1, 1, tzinfo=timezone.utc).timestamp())


START = 1_767_571_200  # 05/01/2026 00:00 UTC, in seconds


@pytest.fixture
def keep_updated(oracle, monkeypatch):
    """The window with its option on: run(seconds, update) lets that time pass and gives the moments when update was called."""
    seconds = [0]

    class Clock(oracle.datetime):
        def timestamp(self):
            return START + seconds[0]

        @classmethod
        def now(cls):
            return cls(2026, 1, 5, 0, seconds[0] // 60 % 60)

    def run(time_, update):
        calls = []

        def started(onlyNew=False):
            calls.append(seconds[0] if onlyNew else "nobody asked for older candles")
            update(START + seconds[0])

        monkeypatch.setattr(oracle, "UpdateAndPredict", started)
        for _ in range(0, time_, 5):
            oracle.KeepCandlesCurrent()
            seconds[0] += 5
        return calls

    monkeypatch.setattr(oracle, "datetime", Clock)
    monkeypatch.setattr(oracle.rootUI, "after", lambda wait, function: None, raising=False)
    monkeypatch.setattr(oracle, "attempts", 0)
    monkeypatch.setattr(oracle, "nextAttempt", 0)
    monkeypatch.setattr(oracle.check_KeepUpdated, "on", True)
    oracle.ClearPredictions()
    return run


def show_predictions(oracle, now):
    for interval, candle in (("15m", 900), ("1h", 3600), ("1d", 3600)):  # 1d: the next 24 hours, from the running one
        oracle.ShowPrediction(interval, now // candle * candle * 1000)


def test_predictions_are_updated_by_themselves_when_a_candle_is_over(oracle, keep_updated):
    # 10 seconds after each 15m candle: before that Binance can still change it
    assert keep_updated(3600, lambda now: show_predictions(oracle, now)) == [0, 910, 1810, 2710]


def test_predictions_are_not_updated_by_themselves_without_the_option(oracle, keep_updated, monkeypatch):
    monkeypatch.setattr(oracle.check_KeepUpdated, "on", False)
    assert keep_updated(3600, lambda now: None) == []


@pytest.mark.parametrize("network, text", [(False, "failed at 00:45, see the terminal"), (True, "")])
def test_update_that_gives_no_prediction_waits_longer_each_time(oracle, keep_updated, capsys, network, text):
    """Without network, or with a clock that is ahead of the one of Binance. A box for each one would fill the screen."""
    def update(now):
        oracle.ClearPredictions()
        if not network:
            raise ConnectionError("Binance did not answer")

    minutes = [0, 1, 3, 7, 15, 30, 45]
    assert keep_updated(3600, update) == [60 * minute for minute in minutes]
    assert oracle.lb_updateFailed.text == text
    assert capsys.readouterr().err.count("ConnectionError: Binance did not answer") == (0 if network else len(minutes))
    # the first one that works puts everything as before
    assert keep_updated(1800, lambda now: show_predictions(oracle, now)) == [3600, 4510]
    assert oracle.lb_updateFailed.text == ""
    assert keep_updated(100, update) == [5410, 5470]  # the next failure waits only a minute again


def test_turning_the_option_off_and_on_tries_again_at_once(oracle, keep_updated, monkeypatch):
    assert keep_updated(100, lambda now: None) == [0, 60]
    monkeypatch.setattr(oracle.check_KeepUpdated, "on", False)
    assert keep_updated(5, lambda now: None) == []
    monkeypatch.setattr(oracle.check_KeepUpdated, "on", True)
    assert keep_updated(5, lambda now: None) == [105]


def test_update_does_not_start_by_itself_inside_another_job(oracle, keep_updated):
    with oracle.dsh.OnlyThisProgram():  # the window answers during a job, so the timer runs too
        assert keep_updated(60, lambda now: None) == []


def test_closing_the_window_stops_the_update_that_started_by_itself(oracle, keep_updated):
    def closed(now):
        raise SystemExit

    with pytest.raises(SystemExit):
        keep_updated(5, closed)


def all_predictions(oracle):
    return [prediction_texts(oracle, interval) for interval in ("1h", "15m", "1d")]


@pytest.mark.parametrize("interval", ["1h", "15m", "1d"])
def test_prediction_disappears_when_the_candles_change(oracle, monkeypatch, interval):
    fake_predictions(oracle, monkeypatch, 101, 100)
    oracle.PredictCandle()
    assert prediction_texts(oracle) != NO_PREDICTION
    candle = make_candles(1, 1)[0][:-1] + [500 * oracle.dsh.DAY_MS]
    run_import(oracle, monkeypatch, lambda: oracle.dsh.AddData2DArray_SQL(f"rawData_{interval}_s", [candle]))
    assert_no_prediction(oracle)
    oracle.ShowClosedCandles()  # nothing is marked without a prediction
    assert_no_prediction(oracle)


@pytest.mark.parametrize("fails", [False, True])
def test_prediction_stays_while_its_candles_are_the_last_ones(oracle, monkeypatch, fails):
    """Without internet nothing new is stored, and the ones of the next hours are still good."""
    def download():
        if fails:
            raise oracle.dsh.req.ConnectionError("no network")

    fake_predictions(oracle, monkeypatch, 101, 100)
    oracle.PredictCandle()
    before = all_predictions(oracle)
    assert all("%" in texts[1] for texts in before)
    try:
        run_import(oracle, monkeypatch, download)
    except ConnectionError:
        assert fails
    oracle.ProcessAllData()
    assert all_predictions(oracle) == before


def test_failed_prediction_does_not_leave_the_previous_one(oracle, monkeypatch):
    fake_predictions(oracle, monkeypatch, 101, 100)
    oracle.PredictCandle()

    def fail(name=None):
        raise ValueError("not enough candles")

    monkeypatch.setattr(oracle.nnm, "PredictNextCandle", fail)
    monkeypatch.setattr(oracle.nnm, "PredictNextDay", fail)
    with pytest.raises(ValueError):
        oracle.PredictCandle()
    assert_no_prediction(oracle)


def test_prediction_shows_its_progress_with_the_buttons_disabled(oracle, monkeypatch):
    fake_predictions(oracle, monkeypatch, 101, 100)
    oracle.PredictCandle()
    seen = []
    monkeypatch.setattr(oracle.rootUI, "update", lambda: seen.append((prediction_texts(oracle, "15m")[1], button_states(oracle))))
    oracle.PredictCandle()
    assert len(seen) == 4  # before each interval and at the end
    assert [text for text, _ in seen][:3] == [" Range : --- "] * 2 + [" Range : predicting... "]  # not the previous one
    assert all(states == ["disabled", "disabled"] for _, states in seen)
    assert button_states(oracle) == ["normal", "normal"]
    assert "%" in prediction_texts(oracle, "15m")[1]


def test_clicks_during_the_last_step_of_a_job_are_handled_before_the_buttons_work_again(oracle, monkeypatch):
    seen = []

    def last_step():
        monkeypatch.setattr(oracle.rootUI, "update", lambda: seen.append(button_states(oracle)))

    run_import(oracle, monkeypatch, last_step)
    assert seen == [["disabled", "disabled"]]


@pytest.mark.parametrize("job", ["AddData", "ProcessAllData", "PredictCandle", "UpdateAndPredict"])
def test_nothing_changes_while_another_window_is_working(oracle, monkeypatch, job):
    """Two windows that process at the same time would store the indicators twice."""
    monkeypatch.setattr(oracle, "SelectedIntervals", lambda: ["1h"])
    monkeypatch.setattr(oracle.dsh, "UpdateRawData", lambda *_: pytest.fail("the other window is changing the candles"))
    oracle.ProcessAllData()
    before = oracle.dsh.GetDataArray_SQL_AllCols("proc_Ord0_Data_1h_s")
    oracle.ShowPrediction("1h", 0, "1.23 %")
    shown = prediction_texts(oracle)
    with closing(sqlite3.connect(oracle.dsh.baseAdress + "/SQLite/market.db-busy", isolation_level=None)) as other:
        other.execute("BEGIN EXCLUSIVE")
        with pytest.raises(ValueError, match="another window of the program is working"):
            getattr(oracle, job)()
    assert oracle.dsh.GetDataArray_SQL_AllCols("proc_Ord0_Data_1h_s") == before
    assert prediction_texts(oracle) == shown
    assert button_states(oracle) == ["normal", "normal"]


def test_another_window_does_not_start_between_the_steps_of_update_and_predict(oracle, monkeypatch):
    steps = []

    def step(name):
        def run(*args, **kwargs):
            with closing(sqlite3.connect(oracle.dsh.baseAdress + "/SQLite/market.db-busy", timeout=0, isolation_level=None)) as other:
                with pytest.raises(sqlite3.OperationalError, match="locked"):
                    other.execute("BEGIN EXCLUSIVE")
            steps.append(name)
        return run

    for name in ("RunImport", "ProcessAllData", "PredictCandle"):  # without their own locks
        monkeypatch.setattr(oracle, name, step(name))
    oracle.UpdateAndPredict()
    assert steps == ["RunImport", "ProcessAllData", "PredictCandle"]


def test_range_of_1h_from_the_other_model_says_why(oracle, monkeypatch, capsys):
    def predict(name):
        if name == "DHL_1h_Q":
            raise ValueError("model is missing : DHL_1h_Q")
        return {"DHL": 101.234, "DP": 100}

    monkeypatch.setattr(oracle.nnm, "PredictNextCandle", predict)
    monkeypatch.setattr(oracle.nnm, "PredictNextDay", lambda: 103)
    set_last_close(oracle, "1h", "50000")
    oracle.PredictCandle()
    assert prediction_texts(oracle)[1:] == [" Range : 1.23 % (80% : 0.68 to 2.34) ", " Price : 49270 to 50740 (80%) ",
                                            " Price change : +0.00 % (not reliable) ", "simpler model used, see the terminal"]
    fake_predictions(oracle, monkeypatch, 101, 100)
    oracle.PredictCandle()
    assert prediction_texts(oracle)[4] == ""  # not left there when the model is back
    output = capsys.readouterr().out
    assert "model is missing : DHL_1h_Q" in output
    assert "15m candles" not in output  # nothing is wrong with them


def test_range_is_shown_without_the_model_of_the_price_change(oracle, monkeypatch, capsys):
    fake_predictions(oracle, monkeypatch, 101.234, 100)
    predict = oracle.nnm.PredictNextCandle

    def without_price_model(name):
        if name == "DP_1h":
            raise ValueError("model is missing : DP_1h")
        return predict(name)

    monkeypatch.setattr(oracle.nnm, "PredictNextCandle", without_price_model)
    set_last_close(oracle, "1h", "50000")
    oracle.PredictCandle()
    assert prediction_texts(oracle)[1:] == [" Range : 1.23 % (80% : 0.68 to 2.34) ", " Price : 49270 to 50740 (80%) ", " Price change : --- ", ""]
    assert "1h price change : model is missing : DP_1h" in capsys.readouterr().out


def test_interval_that_fails_does_not_hide_the_other_predictions(oracle, monkeypatch):
    fake_predictions(oracle, monkeypatch, 101, 100)
    works = oracle.nnm.PredictNextCandle

    def predict(name):
        if name.startswith("DHL_1h"):
            raise ValueError("not enough candles")
        return works(name)

    monkeypatch.setattr(oracle.nnm, "PredictNextCandle", predict)
    with pytest.raises(ValueError, match="^1h : not enough candles$"):
        oracle.PredictCandle()
    assert prediction_texts(oracle) == NO_PREDICTION
    assert "%" in prediction_texts(oracle, "15m")[1] and "%" in prediction_texts(oracle, "1d")[1]


def test_every_interval_that_fails_is_named(oracle, project_models):
    with pytest.raises(ValueError) as error:  # nothing was processed
        oracle.PredictCandle()
    assert [line.split(" : ")[0] for line in str(error.value).splitlines()] == ["1d", "1h", "15m"]
    assert_no_prediction(oracle)


@pytest.fixture
def project_models(oracle, monkeypatch):
    models = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "NN")
    monkeypatch.setattr(oracle.nnm, "fileAdress", models + "/")


def test_trained_models_of_the_project_predict_the_next_candle(oracle, project_models):
    store_1h_candles(oracle, 1_767_571_200_000)
    oracle.ProcessAllData()
    oracle.PredictCandle()
    for interval in ("15m", "1h", "1d"):
        assert re.fullmatch(RANGE_TEXT, prediction_texts(oracle, interval)[1])
        assert re.fullmatch(r" Price : \d+ to \d+ \(80%\) ", prediction_texts(oracle, interval)[2])
    assert re.fullmatch(r" Price change : [+-]\d+\.\d\d % \(not reliable\) ", prediction_texts(oracle)[3])


@pytest.mark.parametrize("hours_behind, model", [(0, "DHL_1h_Q"), (1, "DHL_1h_V"), (None, "DHL_1h_V")])
def test_range_of_1h_uses_the_15m_candles_when_the_last_week_has_them(oracle, project_models, hours_behind, model):
    last_open = 1_767_571_200_000
    store_1h_candles(oracle, last_open)
    oracle.dsh.DeleteLibrary_SQL("rawData_15m_s")
    if hours_behind is not None:
        store_candles(oracle, "15m", HOUR // 4, last_open + HOUR * 3 // 4 - hours_behind * HOUR, 800)
    oracle.ProcessAllData()
    oracle.PredictCandle()
    assert prediction_texts(oracle)[1] == f" Range : {oracle.RangeText(oracle.nnm.PredictNextCandle(model)['DHL'])} "


def test_prediction_names_the_button_to_press_when_the_data_is_not_processed(oracle, project_models):
    store_1h_candles(oracle, 1_767_571_200_000)
    with pytest.raises(ValueError, match="Clear and Process Raw Data"):
        oracle.PredictCandle()


def test_error_of_another_model_is_not_hidden_by_the_one_without_15m_candles(oracle, monkeypatch):
    asked = []

    def fail(name):
        asked.append(name)
        raise ValueError("latest candles have invalid values")

    monkeypatch.setattr(oracle.nnm, "PredictNextCandle", fail)
    with pytest.raises(ValueError, match="invalid values"):
        oracle.PredictRange("DHL_15m_V")
    assert asked == ["DHL_15m_V"]


def test_next_24_hours_are_predicted_from_a_week(oracle, project_models):
    store_1h_candles(oracle, 1_767_571_200_000, 7 * 24)
    oracle.dsh.DeleteLibrary_SQL("rawData_1d_s")  # the daily candles are not used
    oracle.ProcessAllData()
    oracle.PredictCandle()
    assert re.fullmatch(RANGE_TEXT, prediction_texts(oracle, "1d")[1])


def test_few_days_do_not_stop_the_other_predictions(oracle, project_models):
    store_1h_candles(oracle, 1_767_571_200_000, 7 * 24 - 1)
    oracle.ProcessAllData()
    with pytest.raises(ValueError, match="^1h : not enough candles, import more days$"):
        oracle.PredictCandle()
    assert prediction_texts(oracle, "1d")[1] == " Range : needs 7 days of candles "
    assert "%" in prediction_texts(oracle, "15m")[1]


@pytest.mark.parametrize("missing, predicted", [("1h", "15m"), ("15m", "1h")])
def test_interval_without_candles_is_not_predicted(oracle, project_models, missing, predicted):
    store_1h_candles(oracle, 1_767_571_200_000)
    oracle.dsh.DeleteLibrary_SQL(f"rawData_{missing}_s")  # "Add Raw Data" can import a single interval
    oracle.ProcessAllData()
    oracle.PredictCandle()
    assert "---" in prediction_texts(oracle, missing)[1]
    assert "%" in prediction_texts(oracle, predicted)[1]


def press_update_and_predict(oracle, monkeypatch, download):
    """Presses the button with download in place of the real import, and only 1h chosen in the list of intervals."""
    monkeypatch.setattr(oracle.dsh, "UpdateRawData", download)
    monkeypatch.setattr(oracle, "dropdown_TimeInterval", FakeDropdown("1h"), raising=False)
    monkeypatch.setattr(oracle, "dropdown_Amount", FakeDropdown("50 days"), raising=False)
    oracle.UpdateAndPredict()


def test_update_and_predict_starts_from_the_new_candles(oracle, project_models, monkeypatch):
    calls = []
    store_1h_candles(oracle, 1_767_571_200_000 - HOUR)

    def download(days, intervals, spot_true_futures_false):
        calls.append((days, intervals, spot_true_futures_false))
        store_1h_candles(oracle, 1_767_571_200_000)  # 05/01/2026 00:00 UTC

    press_update_and_predict(oracle, monkeypatch, download)
    assert calls == [(50, ["1d", "1h", "15m"], True)]
    candle, candle_range, *_ = prediction_texts(oracle)
    assert candle == " Candle : 2026-01-05 01:00 UTC (closed) "
    assert re.fullmatch(RANGE_TEXT, candle_range)


def test_update_and_predict_only_computes_the_topology_of_the_new_days(oracle, monkeypatch):
    fake_predictions(oracle, monkeypatch, 101, 100)
    candles, computed, compute = make_candles(5 * 96, HOUR // 4, 3), [], oracle.tpm.computeCloudDistances
    monkeypatch.setattr(oracle.tpm, "computeCloudDistances", lambda *clouds: computed.append(clouds) or compute(*clouds))

    def update_to(days):
        def download(*_):
            oracle.dsh.DeleteLibrary_SQL("rawData_15m_s")
            oracle.dsh.AddData2DArray_SQL("rawData_15m_s", candles[:days * 96])

        computed.clear()
        press_update_and_predict(oracle, monkeypatch, download)
        return oracle.dsh.GetDataArray_SQL_AllCols("persistenceDistance_1d")

    # the first day has no distances and the second one has no day before it to be compared with
    assert (len(update_to(4)), len(computed)) == (2, 2)
    rows = update_to(5)
    assert (len(rows), len(computed)) == (3, 1)
    assert oracle.dsh.GetDataArray_SQL("meta_PDD_1d", "dataCount") == [(3,)]

    computed.clear()
    oracle.ProcessAllData()  # "Clear and Process Raw Data" computes all of them again
    assert len(computed) == 3
    assert oracle.dsh.GetDataArray_SQL_AllCols("persistenceDistance_1d") == rows


@pytest.mark.parametrize("missing, box, days", [(None, "2000 days", 1), (None, "", 1), ("1d", "2000 days", 2000), ("15m", "7", 7)])
def test_update_that_starts_by_itself_only_adds_the_new_candles(oracle, monkeypatch, missing, box, days):
    """The days in the box can be for a later press, or somebody is writing them. They are needed when there are no candles."""
    calls = record_calls(monkeypatch, oracle, "UpdateRawData", box)
    if missing:
        oracle.dsh.DeleteLibrary_SQL(f"rawData_{missing}_s")
    monkeypatch.setattr(oracle, "PredictCandle", lambda: None)
    oracle.UpdateAndPredict(onlyNew=True)
    assert calls == [(days, ["1d", "1h", "15m"], True)]


@pytest.mark.parametrize("name, missing", [
    ("PredictCandle", "1h or 15m"), ("ProcessAllData", "1d or 1h or 15m"), ("DebugFunc_2", "1h"), ("DebugFunc_3", "1h"),
    ("ShowPastPredictions", "1h or 15m")])
def test_button_without_any_candles_gives_the_reason(oracle, name, missing):
    for interval in ("1d", "1h", "15m"):
        oracle.dsh.DeleteLibrary_SQL(f"rawData_{interval}_s")
    with pytest.raises(ValueError, match=f"no {missing} candles"):
        getattr(oracle, name)()


def test_processing_without_candles_leaves_no_old_results_and_the_window_usable(oracle):
    oracle.ProcessAllData()
    for interval in ("1d", "1h", "15m"):
        oracle.dsh.DeleteLibrary_SQL(f"rawData_{interval}_s")
    with pytest.raises(ValueError):
        oracle.ProcessAllData()
    assert [label.text for label in oracle.lb_processedCount] == [" Processed Data : 0 candles (0.0 days) "] * 3
    assert button_states(oracle) == ["normal", "normal"]


def test_first_debug_button_asks_for_the_processing_it_shows(oracle):
    with pytest.raises(ValueError, match="Clear and Process Raw Data"):
        oracle.DebugFunc_1()


@pytest.mark.parametrize("missing", ["1h", "15m"])
def test_first_debug_button_asks_for_the_candles_it_compares(oracle, monkeypatch, missing):
    monkeypatch.setattr(plt, "show", lambda: pytest.fail("an empty chart"))
    oracle.dsh.DeleteLibrary_SQL(f"rawData_{missing}_s")
    oracle.ProcessAllData()
    with pytest.raises(ValueError, match=f"there are no {missing} candles, import data first"):
        oracle.DebugFunc_1()


@pytest.mark.parametrize("error", ["ConnectionError", "Timeout"])
def test_import_without_internet_is_explained(oracle, monkeypatch, error):
    def download():
        raise getattr(oracle.dsh.req, error)("HTTPSConnectionPool(host='api.binance.com', port=443): Max retries exceeded")

    with pytest.raises(ConnectionError, match="^Binance did not answer, check the internet connection") as shown:
        run_import(oracle, monkeypatch, download)
    assert "HTTPSConnectionPool" in str(shown.value.__cause__)  # the console still gets it
    assert button_states(oracle) == ["normal", "normal"]


def test_connection_that_is_not_secure_is_explained(oracle, monkeypatch):
    """The internet works: the date of the computer is wrong, or an antivirus or a company opens the connection."""
    def download():
        raise oracle.dsh.req.exceptions.SSLError("certificate verify failed: certificate is not yet valid")

    with pytest.raises(ConnectionError, match="^The connection to Binance is not secure, check the date of the computer") as shown:
        run_import(oracle, monkeypatch, download)
    assert "not yet valid" in str(shown.value.__cause__)
    assert button_states(oracle) == ["normal", "normal"]


def test_refusal_of_binance_is_explained(oracle, monkeypatch):
    def refuse(session, method, url, **kwargs):
        response = oracle.dsh.req.Response()
        response.status_code = 451
        return response

    monkeypatch.setattr(oracle.dsh.req.Session, "request", refuse)
    with pytest.raises(ConnectionError, match="this country or network .451.. The stored candles did not change$") as shown:
        run_import(oracle, monkeypatch, lambda: oracle.dsh.GetBinance("/time", None, True))
    assert shown.type is ConnectionError  # the window shows the sentence of this type, without its name
    assert button_states(oracle) == ["normal", "normal"]


@pytest.mark.parametrize("status, body, shown_type, sentence", [
    (429, b"", ConnectionError, "^Binance is busy .429., try again later. The stored candles did not change$"),
    (500, b"", ConnectionError, "^Binance is busy .500., try again later. The stored candles did not change$"),
    (200, b"<html>Welcome to the hotel</html>", ConnectionError, "can be asking for a login in the browser. The stored candles did not change$"),
    (400, b"", None, "400 Client Error"),  # an error of this program, its details help to find it
])
def test_answer_without_candles_is_explained(oracle, monkeypatch, status, body, shown_type, sentence):
    def answer(session, method, url, **kwargs):
        response = oracle.dsh.req.Response()
        response.status_code, response._content = status, body
        return response

    monkeypatch.setattr(oracle.dsh.req.Session, "request", answer)
    with pytest.raises(Exception, match=sentence) as shown:
        run_import(oracle, monkeypatch, lambda: oracle.dsh.GetBinance("/time", None, True))
    assert shown.type is (shown_type or oracle.dsh.req.HTTPError)
    assert button_states(oracle) == ["normal", "normal"]


def test_error_with_a_sentence_for_the_user_is_shown_without_its_type(oracle, monkeypatch):
    shown = []
    monkeypatch.setattr(messagebox, "showerror", lambda title, message: shown.append(message))
    oracle.uih.showError(ValueError, ValueError("write the number of days"), None)
    oracle.uih.showError(KeyError, KeyError("open"), None)
    assert shown == ["write the number of days", "KeyError: 'open'"]


def test_error_in_a_button_is_shown_in_the_window(oracle, button_commands, monkeypatch, capsys):
    shown = []
    monkeypatch.setattr(messagebox, "showerror", lambda title, message: shown.append(message))
    root = oracle.uih.createUI(*[None] * 12)[0]
    error = ConnectionError("no network")
    root.report_callback_exception(ConnectionError, error, None)  # what Tk calls when a button raises
    assert shown == ["no network"]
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


def test_process_all_data_fills_every_table_and_replaces_what_was_there(oracle):
    oracle.ProcessAllData()
    oracle.ProcessAllData()
    for interval, count in (("1d", 60), ("1h", 60), ("15m", 240)):
        for table in ("proc_Ord0_Data", "proc_Ord1_Data", "secondOrderDelta", "operatorAnalysis"):
            assert len(oracle.dsh.GetDataArray_SQL_AllCols(f"{table}_{interval}_s")) == count
    assert len(oracle.dsh.GetDataArray_SQL_AllCols("nestedVertexComputation_1h_15min_s")) == 60


@pytest.mark.parametrize("imported", ["1d", "1h", "15m"])
def test_processing_skips_the_intervals_without_candles(oracle, imported):
    # "Add Raw Data" can import a single interval
    for interval in ("1d", "1h", "15m"):
        if interval != imported:
            oracle.dsh.DeleteLibrary_SQL(f"rawData_{interval}_s")
    oracle.ProcessAllData()
    for interval in ("1d", "1h", "15m"):
        candles = len(oracle.dsh.GetDataArray_SQL_AllCols(f"rawData_{interval}_s"))
        for table in ("proc_Ord0_Data", "proc_Ord1_Data", "secondOrderDelta", "operatorAnalysis"):
            assert len(oracle.dsh.GetDataArray_SQL_AllCols(f"{table}_{interval}_s")) == candles


def printed(oracle, monkeypatch, capsys, name, interval):
    monkeypatch.setattr(oracle, "dropdown_TimeInterval", FakeDropdown(interval), raising=False)
    capsys.readouterr()
    getattr(oracle, name)()
    return [line for line in capsys.readouterr().out.splitlines() if "Get Data" not in line]


@pytest.mark.parametrize("name, columns", [("PrintRawData", (8, 8, 8)), ("PrintProcData", (16, 10, 8))])
def test_print_buttons_describe_the_chosen_interval(oracle, monkeypatch, capsys, name, columns):
    oracle.ProcessAllData()
    lines = [f"{interval} :  Data rows : {rows} ||  data cols : {count}"
             for interval, rows, count in zip(("1d", "1h", "15m"), (60, 60, 240), columns)]
    assert printed(oracle, monkeypatch, capsys, name, "all") == lines
    assert printed(oracle, monkeypatch, capsys, name, "15m") == lines[2:]


@pytest.mark.parametrize("name", ["PrintRawData", "PrintProcData"])
def test_printing_without_candles_says_so(oracle, monkeypatch, capsys, name):
    oracle.dsh.DeleteLibrary_SQL("rawData_1d_s")
    assert printed(oracle, monkeypatch, capsys, name, "1d") == ["1d :  No Data"]


def test_print_meta_data_describes_the_chosen_interval(oracle, monkeypatch, capsys):
    oracle.dsh.dataBase.execute("UPDATE rawData_15m_meta_s SET lastUpdateDate='20-12-2026 10:20', lastEndTime=1")
    monkeypatch.setattr(oracle, "dropdown_TimeInterval", FakeDropdown("15m"), raising=False)
    oracle.PrintMetaData()
    assert capsys.readouterr().out.splitlines() == [
        "15m : 240 candles, from 1970-01-01 00:00 UTC to 1970-01-03 11:45 UTC, updated 20-12-2026 10:20"]


def test_print_meta_data_of_all_says_which_interval_has_no_candles(oracle, monkeypatch, capsys):
    oracle.dsh.DeleteLibrary_SQL("rawData_1h_s")
    monkeypatch.setattr(oracle, "dropdown_TimeInterval", FakeDropdown("all"), raising=False)
    capsys.readouterr()
    oracle.PrintMetaData()
    lines = capsys.readouterr().out.splitlines()
    assert [line.split(" : ")[0] for line in lines] == ["1d", "1h", "15m"]
    assert lines[1] == "1h : no candles"


@pytest.mark.parametrize("name", ["DebugFunc_1", "DebugFunc_2", "DebugFunc_3"])
def test_debug_buttons_run(oracle, name):
    oracle.ProcessAllData()
    getattr(oracle, name)()


@pytest.mark.parametrize("name, titles, table, columns", [
    ("DebugFunc_1", ["distance from the 1h candle to its 15m candles", "distance between the 15m candles"],
     "nestedVertexComputation_1h_15min_s", "VTM,VTV"),
    ("DebugFunc_3", ["close", "volume", "taker buy volume", "trade count"],
     "secondOrderDelta_1h_s", "close_SOD,volume_SOD,makerVolume_SOD,tradeCount_SOD"),
])
def test_debug_charts_say_what_each_panel_shows(oracle, monkeypatch, name, titles, table, columns):
    oracle.ProcessAllData()
    figures = []
    monkeypatch.setattr(plt, "show", lambda: figures.append(plt.gcf()))
    getattr(oracle, name)()
    assert [ax.get_title() for ax in figures[0].axes] == titles
    assert figures[0].axes[-1].get_xlabel() == "1h candle, oldest first"
    for ax, stored in zip(figures[0].axes, np.array(oracle.dsh.GetDataArray_SQL(table, columns), dtype=float).T):
        shown = ax.lines[0].get_ydata() if ax.lines else np.ma.filled(ax.collections[0].get_offsets(), np.nan)[:, 1]
        np.testing.assert_allclose(shown, stored[-len(shown):])
        assert len(shown) >= len(stored) - 1  # the chart of the changes leaves the first candle out
    plt.close(figures[0])


def show_past(oracle, monkeypatch):
    figures = []
    monkeypatch.setattr(plt, "show", lambda: figures.append(plt.gcf()))
    oracle.ShowPastPredictions()
    plt.close(figures[0])
    return figures[0]


def past_ranges(*ranges):
    """As nnm.PastRanges gives them: open time, predicted, real and how far the price went, the high as a percentage of the low."""
    return np.array([[i * HOUR, 100 + predicted, 100 + real, 100 + (moved[0] if moved else real)]
                     for i, (predicted, real, *moved) in enumerate(ranges)])


def test_past_predictions_are_compared_with_what_happened(oracle, monkeypatch):
    # the limits of a prediction of 1 % are 0.55 and 1.9 %, and the price does not go further than 1.2 %
    past = {"DHL_15m_V": past_ranges((1, 0.54, 0.54), (1, 0.56, 0.5), (1, 1.89, 1.19), (1, 1.91, 1.21), (2, 1.91, 1.91)),
            "DHL_1h_Q": past_ranges(*[(1, 1)] * 3, (1, 3)),
            None: past_ranges(*[(1, 9)] * 500, *[(4, 3)] * 1000)}  # only the last thousand count
    monkeypatch.setattr(oracle.nnm, "PastRanges", past.get)
    figure = show_past(oracle, monkeypatch)
    assert [ax.get_title() for ax in figure.axes] == [
        "next 15m candle : of the last 5, 60 % of the ranges and 80 % of the prices stayed between their limits",
        "next 1h candle : of the last 4, 75 % of the ranges and 75 % of the prices stayed between their limits",
        "next 24 hours : of the last 1000, 100 % of the ranges and 100 % of the prices stayed between their limits"]
    legend, = figure.legends
    names = [text.get_text() for text in legend.get_texts()]
    assert names == ["limits (80%)", "predicted", "real", "real, outside the limits"]
    band, inside, outside = figure.axes[0].collections
    assert [x.get_label() for x in (band, *figure.axes[0].lines, inside, outside)] == names
    np.testing.assert_allclose(figure.axes[0].lines[0].get_ydata(), [1, 1, 1, 1, 2])
    assert figure.axes[0].lines[0].get_xdata().tolist() == [datetime(1970, 1, 1, hour) for hour in range(5)]  # in UTC, as the axis says
    assert [len(ax.lines[0].get_xdata()) for ax in figure.axes] == [5, 4, 168]  # and only a week of them is drawn
    np.testing.assert_allclose(inside.get_offsets()[:, 1], [0.56, 1.89, 1.91])
    np.testing.assert_allclose(outside.get_offsets()[:, 1], [0.54, 1.91])
    heights = band.get_paths()[0].vertices[:, 1]
    assert (heights.min(), heights.max()) == pytest.approx((0.55, 3.8))


def test_past_predictions_without_15m_candles_use_the_same_model_as_the_window(oracle, monkeypatch):
    past = {"DHL_1h_V": past_ranges((1, 1)), None: past_ranges((1, 9))}
    monkeypatch.setattr(oracle.nnm, "PastRanges", lambda model: past.get(model, np.empty((0, 4))))
    assert [ax.get_title().split(" : ")[0] for ax in show_past(oracle, monkeypatch).axes] == ["next 1h candle, simpler model", "next 24 hours"]


def test_past_predictions_leave_the_current_ones_in_the_window(oracle, monkeypatch):
    fake_predictions(oracle, monkeypatch, 101, 100)
    oracle.PredictCandle()
    before = prediction_texts(oracle)
    states = []
    monkeypatch.setattr(oracle.rootUI, "update", lambda: states.append(button_states(oracle)))
    monkeypatch.setattr(oracle.nnm, "PastRanges", lambda model: past_ranges((1, 1)))
    show_past(oracle, monkeypatch)
    assert prediction_texts(oracle) == before != NO_PREDICTION
    assert states and all(state == ["disabled"] * 2 for state in states)  # with years of candles it takes seconds
    assert button_states(oracle) == ["normal"] * 2


def test_past_predictions_show_what_has_enough_candles(oracle, monkeypatch, project_models):
    oracle.ProcessAllData()  # 240 candles of 15m, the first prediction needs 168, and only 60 of 1h
    assert [ax.get_title().split(" : ")[0] for ax in show_past(oracle, monkeypatch).axes] == ["next 15m candle"]
    oracle.dsh.cursor.execute(f"DELETE FROM rawData_15m_s WHERE openTime >= {100 * HOUR // 4}")
    oracle.ProcessAllData()
    with pytest.raises(ValueError, match="not enough candles, import more days"):
        oracle.ShowPastPredictions()
