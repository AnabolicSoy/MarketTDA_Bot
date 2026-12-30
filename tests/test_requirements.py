import ast
import re
import shutil
import subprocess
import sys
import venv
from importlib.metadata import packages_distributions
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent


def imported_packages(path):
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            yield from (alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            yield node.module.split(".")[0]


def test_every_imported_package_is_in_the_requirements():
    # A package that only comes with another one is gone when that one stops needing it
    lines = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    required = {re.split("[=<>]", line)[0].strip().lower() for line in lines}
    programs = list(ROOT.glob("*.py"))
    own = {path.stem for path in programs}
    names = {name for path in programs for name in imported_packages(path)} - own - sys.stdlib_module_names
    distributions = packages_distributions()
    missing = {name for name in names if not required & {d.lower() for d in distributions.get(name, [])}}
    assert "numpy" in names and missing == set()


@pytest.mark.skipif(sys.platform != "win32", reason="start.bat is for Windows")
def test_double_click_keeps_the_window_open_after_any_failure(tmp_path):
    venv.create(tmp_path / ".venv")
    for name in ("requirements.txt", ".venv/installed.txt"):  # nothing to install
        (tmp_path / name).write_text("")
    shutil.copy(ROOT / "start.bat", tmp_path)
    for code, expected in [(0, 0), (1, 1), (-1073741819, 1)]:  # the last one is a crash of Python itself
        (tmp_path / "The_Market_Oracle.py").write_text(f"import os; os._exit({code})")
        run = subprocess.run(["cmd", "/d", "/c", str(tmp_path / "start.bat")], stdin=subprocess.DEVNULL, capture_output=True, timeout=60)
        assert (run.returncode, bool(run.stdout)) == (expected, expected == 1), code  # "Press any key", only after a failure
