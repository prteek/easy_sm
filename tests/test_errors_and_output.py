"""Every error knows its exit code, one handler prints it, and Output decides how."""

import json

import pytest
import typer
from typer.testing import CliRunner

from easy_sm.__main__ import app
from easy_sm.errors import (
    CloudError,
    ConfigError,
    DockerError,
    EasySmError,
    ImageError,
    InvalidValue,
    StillRunning,
    UsageError,
)
from easy_sm.handler import ErrorHandlingGroup, Run
from easy_sm.output import Format, JsonOutput, Output, TableOutput

runner = CliRunner()


# --- errors ---


@pytest.mark.parametrize(
    ("error", "code"),
    [(ConfigError, 1), (ImageError, 1), (DockerError, 1), (CloudError, 1), (InvalidValue, 1), (UsageError, 2), (StillRunning, 130)],
)
def test_each_error_knows_its_exit_code(error, code):
    assert issubclass(error, EasySmError)
    assert error("message").exit_code == code


def test_invalid_value_is_still_a_value_error():
    assert issubclass(InvalidValue, ValueError)


# --- output ---


def test_table_and_json_show_the_same_rows_each_in_its_own_format(capsys):
    data, lines = [{"name": "churn"}], ["churn"]
    TableOutput().show(data, lines)
    assert capsys.readouterr().out == "churn\n"
    JsonOutput().show(data, lines)
    assert json.loads(capsys.readouterr().out) == data


def test_errors_go_to_stderr_as_text_or_json(capsys):
    TableOutput().error("broken", 2)
    JsonOutput().error("broken", 2)
    captured = capsys.readouterr()
    text, as_json = captured.err.splitlines()
    assert captured.out == ""
    assert text == "broken"
    assert json.loads(as_json) == {"error": "broken", "code": 2}


def test_format_option_chooses_the_output():
    assert isinstance(Output.for_format(Format.table), TableOutput)
    assert isinstance(Output.for_format(Format.json), JsonOutput)


# --- the handler ---


def app_raising(error: BaseException) -> typer.Typer:
    """An app like easy_sm's, with a nested command that raises."""
    root, group = typer.Typer(cls=ErrorHandlingGroup), typer.Typer()
    root.add_typer(group, name="group")

    @root.callback()
    def main(ctx: typer.Context) -> None:
        ctx.obj = Run()

    @group.command()
    def first() -> None:
        raise error

    @group.command()
    def second() -> None: ...

    return root


def test_an_error_in_a_nested_command_becomes_a_message_and_its_exit_code():
    result = runner.invoke(app_raising(UsageError("choose one")), ["group", "first"])
    assert (result.exit_code, result.stdout, result.stderr) == (2, "", "choose one\n")


@pytest.mark.parametrize("bug", [KeyError("bug"), ValueError("bug")])
def test_an_unexpected_error_is_not_hidden(bug):
    """Only our own errors are messages. InvalidValue is one, a plain ValueError is a bug in easy_sm."""
    result = runner.invoke(app_raising(bug), ["group", "first"])
    assert result.exception is bug


def test_json_errors_do_not_leak_into_the_next_command(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # no easy_sm.toml here
    first = runner.invoke(app, ["env", "--format", "json"])
    second = runner.invoke(app, ["build"])
    assert first.stderr.startswith("{")
    assert second.stderr.startswith("easy_sm.toml not found")
