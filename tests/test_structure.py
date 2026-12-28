"""The library is classes: every concept has one home, and functions don't collect beside them.

Only commands/ and __main__.py may define functions, because Typer builds the command line from them.
runtime/ runs inside the image and scaffold/ belongs to the user, so neither is part of this.
"""

import ast
from pathlib import Path

import pytest

import easy_sm

PACKAGE = Path(easy_sm.__file__).parent
LIBRARY = sorted(p for p in PACKAGE.glob("*.py") if p.name != "__main__.py")


@pytest.mark.parametrize("module", LIBRARY, ids=lambda p: p.name)
def test_library_functions_live_on_a_class(module):
    body = ast.parse(module.read_text()).body
    assert [n.name for n in body if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)] == []


@pytest.mark.parametrize("module", LIBRARY, ids=lambda p: p.name)
def test_the_library_does_not_import_the_commands(module):
    """Commands use the library, never the other way round."""
    names = [n.module or "" for n in ast.walk(ast.parse(module.read_text())) if isinstance(n, ast.ImportFrom)]
    assert not [name for name in names if name.startswith(("easy_sm.commands", "easy_sm.__main__"))]
