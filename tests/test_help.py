"""--help shows every help text in full. Typer draws help with Rich, which reads [word] as a
style tag and drops it, so bracketed text such as [models.NAME] must be written as \\[models.NAME]."""

import re
from typing import Any

import pytest
import typer
from typer.testing import CliRunner

from easy_sm.__main__ import app

BRACKETED = re.compile(r"\\?\[[^\]\s]+\]")


def commands(group: Any, path: tuple[str, ...] = ()) -> list[tuple[tuple[str, ...], Any]]:
    """Every command, with the words that call it, e.g. (("endpoints", "deploy"), command)."""
    found = []
    for name, command in group.commands.items():
        if hasattr(command, "commands"):  # a group such as `endpoints`
            found += commands(command, (*path, name))
        else:
            found.append(((*path, name), command))
    return found


def help_texts(command: Any) -> list[str]:
    return [command.help or ""] + [getattr(p, "help", None) or "" for p in command.params]


ALL = commands(typer.main.get_command(app))


@pytest.mark.parametrize(("path", "command"), ALL, ids=[" ".join(p) for p, _ in ALL])
def test_bracketed_words_in_help_are_shown(path, command):
    wanted = {token.lstrip("\\") for text in help_texts(command) for token in BRACKETED.findall(text)}
    shown = CliRunner().invoke(app, [*path, "--help"], env={"COLUMNS": "300", "NO_COLOR": "1"}).output
    assert {token for token in wanted if token not in shown} == set()
