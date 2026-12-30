import ast
import os
import re
import shutil
import subprocess
import sys
import venv
from importlib.metadata import packages_distributions
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
LIMIT = 600  # seconds, only for a program that never ends. A busy computer takes minutes where a free one takes seconds


def imported_packages(path):
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            yield from (alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            yield node.module.split(".")[0]


def packages(file):
    lines = (ROOT / file).read_text(encoding="utf-8").splitlines()
    return {re.split("[=<>]", line)[0].strip().lower() for line in lines if not line.startswith("-r")}


def test_every_imported_package_is_in_the_requirements():
    # A package that only comes with another one is gone when that one stops needing it
    required = packages("requirements.txt") | packages("requirements-window.txt")
    programs = list(ROOT.glob("*.py"))
    own = {path.stem for path in programs}
    names = {name for path in programs for name in imported_packages(path)} - own - sys.stdlib_module_names
    distributions = packages_distributions()
    missing = {name for name in names if not required & {d.lower() for d in distributions.get(name, [])}}
    assert "numpy" in names and missing == set()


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
def test_double_click_says_what_to_do_when_the_python_of_the_folder_is_gone(tmp_path):
    venv.create(tmp_path / ".venv")
    settings = tmp_path / ".venv/pyvenv.cfg"
    settings.write_text(re.sub(r"(home|executable) = .*", r"\1 = C:\\no python here", settings.read_text()))
    assert "Delete the folder .venv" in run_starter(tmp_path)


@pytest.mark.skipif(sys.platform != "win32", reason="start.bat is for Windows")
@pytest.mark.parametrize("code, installed", [(0, True), (1, False)])
def test_double_click_installs_the_packages_until_it_works_once(tmp_path, code, installed):
    venv.create(tmp_path / ".venv")
    pip = tmp_path / ".venv/Lib/site-packages/pip"
    pip.mkdir()
    (pip / "__main__.py").write_text(f"raise SystemExit({code})")
    run_starter(tmp_path)  # there is no program to open
    assert (tmp_path / ".venv/installed.txt").exists() == installed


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


@pytest.mark.skipif(sys.platform != "win32", reason="start.bat is for Windows")
@pytest.mark.parametrize("change, works", [("", True), ("sys.version_info = (3, 11, 9)", False), ("sys.version = sys.version.replace('AMD64', 'ARM64')", False)])
def test_double_click_finds_a_python_without_py(tmp_path, change, works):
    """The one of the Microsoft Store and others only have the command python. An old one, or one that is not x64, can not install the packages."""
    commands, program = tmp_path / "commands", tmp_path / "program"
    commands.mkdir()
    program.mkdir()
    (commands / "sitecustomize.py").write_text(f"import sys; {change}")  # Python runs it when it starts
    (commands / "python.bat").write_text(f'@set "PYTHONPATH={commands}"\n@"{Path(sys.base_prefix) / "python.exe"}" %*')
    (program / "requirements-window.txt").write_text("")  # nothing to install
    (program / "The_Market_Oracle.py").write_text("import sys; print('opened with', sys.prefix)")
    shutil.copy(ROOT / "start.bat", program)
    env = dict(os.environ, PATH=os.pathsep.join([str(commands), os.path.join(os.environ["SystemRoot"], "System32")]))
    run = subprocess.run(["cmd", "/d", "/c", str(program / "start.bat")], stdin=subprocess.DEVNULL, capture_output=True,
                         errors="replace", timeout=LIMIT, env=env)
    assert (f"opened with {program / '.venv'}" in run.stdout, "Install Python" in run.stdout) == (works, not works), run.stdout
    assert run.returncode == (0 if works else 1)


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
