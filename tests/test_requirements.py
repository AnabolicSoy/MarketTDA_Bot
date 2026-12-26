import ast
import re
import sys
from importlib.metadata import packages_distributions
from pathlib import Path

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
