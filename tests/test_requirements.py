import ast
import os
import re
import shutil
import subprocess
import sys
import time
import venv
from importlib.metadata import packages_distributions, requires
from pathlib import Path

import pytest
from packaging.requirements import Requirement

ROOT = Path(__file__).parent.parent
PYTHON = Path(sys.base_prefix) / "python.exe"
FAST = "--without-pip"  # for a venv, whose pip takes half a minute to install. Other commands of Python ignore it at the end
LIMIT = 600  # seconds, only for a program that never ends. A busy computer takes minutes where a free one takes seconds


def imported_packages(path):
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            yield from (alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            yield node.module.split(".")[0]


def packages(file):
    lines = (ROOT / file).read_text(encoding="utf-8").splitlines()
    return {re.split("[=<>]", line)[0].strip().lower() for line in lines if not line.startswith(("-", "#"))}


def test_every_imported_package_is_in_the_requirements():
    # A package that only comes with another one is gone when that one stops needing it
    required = packages("requirements.txt") | packages("requirements-window.txt")
    programs = list(ROOT.glob("*.py"))
    own = {path.stem for path in programs}
    names = {name for path in programs for name in imported_packages(path)} - own - sys.stdlib_module_names
    distributions = packages_distributions()
    missing = {name for name in names if not required & {d.lower() for d in distributions.get(name, [])}}
    assert "numpy" in names and missing == set()


def test_every_installed_package_has_a_tested_version():
    """Also the ones that nobody chose: a new version of them could break a program that nobody touched."""
    chosen = set().union(*(packages(f"requirements{x}.txt") for x in ("", "-window", "-dev")))
    needed, new = set(), chosen
    while new:
        found = [Requirement(line) for name in new for line in requires(name) or []]
        names = {re.sub("[-_.]+", "-", x.name).lower() for x in found if not x.marker or x.marker.evaluate({"extra": ""})}
        needed, new = needed | new, names - needed - new
    assert "-c constraints.txt" in (ROOT / "requirements-window.txt").read_text(encoding="utf-8").splitlines()
    assert "pillow" in needed and needed - chosen - packages("constraints.txt") == {"certifi"}


def test_the_window_starts_without_the_packages_of_the_training(tmp_path):
    """start.bat does not install them, they are three quarters of the size."""
    assert "-r requirements-window.txt" in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    assert packages("requirements.txt") == {"keras", "tensorflow"}
    block = f"import sys; sys.path.insert(0, {str(ROOT)!r}); sys.modules.update(keras=None, tensorflow=None); import The_Market_Oracle; print('loaded', *sys.modules)"  # importing them fails
    (tmp_path / "SQLite").mkdir()  # the program opens the database of the current folder, it must not be the one of the user
    run = subprocess.run([sys.executable, "-c", block], cwd=tmp_path, capture_output=True, errors="replace", timeout=LIMIT)
    assert run.returncode == 0, run.stderr
    loaded = set(run.stdout.splitlines()[-1].split())
    assert "customtkinter" in loaded  # and none of the ones that are only used after a click: the window opened in 8 s with them, in 3 s without
    assert not loaded & {"gudhi", "ot", "matplotlib", "openpyxl", "scipy", "sklearn"}


@pytest.mark.skipif(sys.platform != "win32", reason="start.bat is for Windows")
def test_double_click_keeps_the_window_open_after_any_failure(tmp_path):
    venv.create(tmp_path / ".venv")
    for name in ("requirements-window.txt", ".venv/installed.txt"):  # nothing to install
        (tmp_path / name).write_text("")
    shutil.copy(ROOT / "start.bat", tmp_path)
    for code, expected in [(0, 0), (1, 1), (-1073741819, 1)]:  # the last one is a crash of Python itself
        (tmp_path / "The_Market_Oracle.py").write_text(f"import os; os._exit({code})")
        run = subprocess.run(["cmd", "/d", "/c", str(tmp_path / "start.bat")], stdin=subprocess.DEVNULL, capture_output=True, timeout=LIMIT)
        opening, _, after = run.stdout.partition(b"some seconds.")
        assert b"Opening the program" in opening
        assert (run.returncode, bool(after.strip())) == (expected, expected == 1), code  # "Press any key", only after a failure


def run_starter(folder):
    shutil.copy(ROOT / "requirements-window.txt", folder)
    shutil.copy(ROOT / "start.bat", folder)
    run = subprocess.run(["cmd", "/d", "/c", str(folder / "start.bat")], stdin=subprocess.DEVNULL, capture_output=True, errors="replace", timeout=LIMIT)
    assert run.returncode == 1
    return run.stdout


@pytest.mark.skipif(sys.platform != "win32", reason="start.bat is for Windows")
@pytest.mark.parametrize("crash", [False, True])
def test_double_click_says_what_to_do_when_the_python_of_the_folder_does_not_start(tmp_path, crash):
    venv.create(tmp_path / ".venv")
    if crash:
        (tmp_path / ".venv/Lib/site-packages/sitecustomize.py").write_text("import os; os._exit(-1073741819)")
    else:
        settings = tmp_path / ".venv/pyvenv.cfg"
        settings.write_text(re.sub(r"(home|executable) = .*", r"\1 = C:\\no python here", settings.read_text()))
    assert "Delete the folder .venv" in run_starter(tmp_path)


@pytest.mark.skipif(sys.platform != "win32", reason="start.bat is for Windows")
@pytest.mark.parametrize("code, installed", [(0, True), (1, False), (-1073741819, False)])  # the last one is a crash of Python
def test_double_click_installs_the_packages_until_it_works_once(tmp_path, code, installed):
    venv.create(tmp_path / ".venv")
    pip = tmp_path / ".venv/Lib/site-packages/pip"
    pip.mkdir()
    (pip / "__main__.py").write_text(f"import os; os._exit({code})")
    run_starter(tmp_path)  # there is no program to open
    assert (tmp_path / ".venv/installed.txt").exists() == installed


@pytest.mark.skipif(sys.platform != "win32", reason="start.bat is for Windows")
def test_double_click_installs_again_the_package_that_was_cut_in_the_middle(tmp_path):
    """pip sees the metadata, takes the package as installed and leaves it without the other files."""
    venv.create(tmp_path / ".venv")
    site = tmp_path / ".venv/Lib/site-packages"
    for file in ("whole-1.0.dist-info/METADATA", "whole-1.0.dist-info/RECORD", "cut-1.0.dist-info/METADATA"):
        (site / file).parent.mkdir(exist_ok=True)
        (site / file).write_text("")
    (site / "pip.py").write_text("import glob; print('pip sees', *glob.glob('*.dist-info', root_dir=__file__[:-6]))")
    assert "pip sees whole-1.0.dist-info\n" in run_starter(tmp_path)


@pytest.mark.skipif(sys.platform != "win32", reason="start.bat is for Windows")
def test_only_one_window_installs_the_packages(tmp_path):
    venv.create(tmp_path / ".venv")
    begun, end = tmp_path / "begun", tmp_path / "end"
    (tmp_path / ".venv/Lib/site-packages/pip.py").write_text(f"""import os, time
open({str(begun)!r}, "x")  # fails the second time
while not os.path.exists({str(end)!r}): time.sleep(.05)""")
    for name in ("requirements-window.txt", "start.bat"):
        shutil.copy(ROOT / name, tmp_path)
    first = subprocess.Popen(["cmd", "/d", "/c", str(tmp_path / "start.bat")], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        while not begun.exists():
            assert first.poll() is None
            time.sleep(.05)
        second = subprocess.run(first.args, stdin=subprocess.DEVNULL, capture_output=True, errors="replace", timeout=LIMIT)
        assert "wait for it" in second.stdout and "FileExistsError" not in second.stderr
        assert not (tmp_path / ".venv/installed.txt").exists()
    finally:
        end.write_text("")
        first.wait(LIMIT)
    assert (tmp_path / ".venv/installed.txt").exists()


@pytest.mark.skipif(sys.platform != "win32", reason="start.bat is for Windows")
def test_double_click_inside_the_zip_says_to_extract_it(tmp_path):
    shutil.copy(ROOT / "start.bat", tmp_path)  # Windows takes only this file out of it
    run = subprocess.run(["cmd", "/d", "/c", str(tmp_path / "start.bat")], stdin=subprocess.DEVNULL, capture_output=True, errors="replace", timeout=LIMIT)
    assert run.returncode == 1 and "extract all of it" in run.stdout
    assert not (tmp_path / ".venv").exists()


@pytest.mark.skipif(sys.platform != "win32", reason="start.bat is for Windows")
def test_second_double_click_during_the_installation_says_to_wait(tmp_path):
    venv.create(tmp_path / ".venv")  # pip is not there yet, as in the first seconds of the other window
    assert "If another window is installing them, wait for it" in run_starter(tmp_path)


@pytest.mark.skipif(sys.platform != "win32", reason="start.bat is for Windows")
def test_double_click_does_not_only_blame_python_when_the_folder_can_not_be_written(tmp_path):
    (tmp_path / ".venv").write_text("")  # the folder can not be created, as in one where nobody can write
    assert "move this folder to one where you can write" in run_starter(tmp_path)


def start_with(tmp_path, **commands):
    """Runs start.bat on a computer that only has these commands, with a program that needs no packages."""
    folder, program = tmp_path / "commands", tmp_path / "program"
    folder.mkdir()
    program.mkdir(exist_ok=True)
    for name, lines in commands.items():
        (folder / f"{name}.bat").write_text("@echo off\n" + lines)
    (program / "requirements-window.txt").write_text("")
    (program / "pip.py").write_text("")  # nothing to install
    (program / "The_Market_Oracle.py").write_text("import sys; print('opened with', sys.prefix)")
    shutil.copy(ROOT / "start.bat", program)
    env = dict(os.environ, PATH=os.pathsep.join([str(folder), os.path.join(os.environ["SystemRoot"], "System32")]))
    run = subprocess.run(["cmd", "/d", "/c", str(program / "start.bat")], stdin=subprocess.DEVNULL, capture_output=True,
                         errors="replace", timeout=LIMIT, env=env)
    works = f"opened with {program / '.venv'}" in run.stdout
    assert ("Install Python" in run.stdout, run.returncode) == (not works, 0 if works else 1), run.stdout
    return works


@pytest.mark.skipif(sys.platform != "win32", reason="start.bat is for Windows")
@pytest.mark.parametrize("change, works", [("", True), ("sys.version_info = (3, 11, 9)", False), ("sys.version = sys.version.replace('AMD64', 'ARM64')", False)])
def test_double_click_finds_a_python_without_py(tmp_path, change, works):
    """The one of the Microsoft Store and others only have the command python. An old one, or one that is not x64, can not install the packages."""
    (tmp_path / "sitecustomize.py").write_text(f"import sys; {change}")  # Python runs it when it starts
    assert start_with(tmp_path, python=f'set "PYTHONPATH={tmp_path}"\n"{PYTHON}" %* {FAST}') == works


@pytest.mark.skipif(sys.platform != "win32", reason="start.bat is for Windows")
@pytest.mark.parametrize("other_fits", [False, True])
def test_double_click_asks_the_install_manager_for_a_missing_python(tmp_path, other_fits):
    """python.org gives it with 3.15, which has no gudhi. It installs another one after exec, else it ends with this negative code."""
    manager = f'if not "%1"=="exec" exit /b -1610612730\necho %2>"{tmp_path / "asked"}"\n"{PYTHON}" %3 %4 %5 {FAST}'
    if other_fits:  # then the folder is what is wrong, and a second Python would not help
        (tmp_path / "program").mkdir()
        (tmp_path / "program/.venv").write_text("")
    works = start_with(tmp_path, py=manager, python=f'"{PYTHON}" %*' if other_fits else "exit /b 1")
    assert (works, (tmp_path / "asked").exists()) == (not other_fits, not other_fits)


@pytest.mark.skipif(sys.platform != "win32", reason="the runtime of Visual C++ is a file of Windows")
@pytest.mark.parametrize("first", ["LoadPackages()", "computePersistenceDistance([[0, 1]], [[0, 2]])"])
def test_topology_does_not_need_visual_c_from_windows(first):
    """POT needs msvcp140.dll and does not bring it. Not every Windows has it, scikit-learn brings its own."""
    block = f"""import ctypes, sys
sys.path.insert(0, {str(ROOT)!r})
import TopologyModule
TopologyModule.{first}
windows, path = ctypes.WinDLL("kernel32"), ctypes.create_unicode_buffer(1000)
windows.GetModuleHandleW.restype = ctypes.c_void_p
windows.GetModuleFileNameW(ctypes.c_void_p(windows.GetModuleHandleW("msvcp140.dll")), path, 1000)
print(path.value)"""
    run = subprocess.run([sys.executable, "-c", block], capture_output=True, errors="replace", timeout=LIMIT)
    assert run.returncode == 0, run.stderr
    assert "sklearn" in run.stdout.splitlines()[-1]


@pytest.mark.skipif(sys.platform != "win32", reason="start.bat is for Windows")
def test_double_click_works_in_a_network_folder(tmp_path):
    r"""cmd can not enter a folder such as \\server\folder, pushd gives it a letter until popd."""
    network = Path(rf"\\localhost\{tmp_path.drive[0]}$", *tmp_path.parts[1:])
    if not os.path.exists(network):
        pytest.skip("this computer does not share its disk with itself")
    (tmp_path / ".venv").write_text("")  # stops at the first step after finding the files of the program
    assert "The folder .venv could not be created" in run_starter(network)
    lines = (ROOT / "start.bat").read_text().splitlines()
    before = [lines[x - 1] for x, line in enumerate(lines) if line.startswith("exit /b")]
    assert before == ["popd", "popd"]


@pytest.mark.skipif(sys.platform != "win32", reason="start.bat is for Windows")
@pytest.mark.parametrize("variable", ["PYTHONHOME", "PYTHONPATH"])
def test_double_click_ignores_what_another_python_left_in_windows(tmp_path, monkeypatch, variable):
    """Some programs set these variables for their own Python, and every other one then takes the packages of that one."""
    (tmp_path / "sitecustomize.py").write_text("raise SystemExit('packages of another Python')")
    monkeypatch.setenv(variable, str(tmp_path))
    assert start_with(tmp_path, py=f'"{PYTHON}" %2 %3 %4 {FAST}')
