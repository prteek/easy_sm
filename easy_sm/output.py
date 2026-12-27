"""How a command prints its result and its errors: text for people, JSON for scripts and agents."""

import json
from abc import ABC, abstractmethod
from collections.abc import Iterable
from enum import Enum
from typing import Any

import typer


class Format(str, Enum):
    table = "table"
    json = "json"


class Output(ABC):
    """Results go to stdout, errors to stderr. A command passes both forms and doesn't ask which is used."""

    @abstractmethod
    def show(self, data: Any, lines: Iterable[str]) -> None:
        """Print a result: data is its JSON form, lines its text form."""

    @abstractmethod
    def error(self, message: str, code: int) -> None:
        """Print why the command failed."""

    @staticmethod
    def for_format(fmt: Format) -> "Output":
        return JsonOutput() if fmt is Format.json else TableOutput()


class TableOutput(Output):
    def show(self, data: Any, lines: Iterable[str]) -> None:
        for line in lines:
            typer.echo(line)

    def error(self, message: str, code: int) -> None:
        typer.echo(message, err=True)


class JsonOutput(Output):
    def show(self, data: Any, lines: Iterable[str] = ()) -> None:
        typer.echo(json.dumps(data, indent=2, default=self._encode))

    def error(self, message: str, code: int) -> None:
        typer.echo(json.dumps({"error": message, "code": code}), err=True)

    @staticmethod
    def _encode(value: Any) -> str:
        """Dates in ISO format, anything else json doesn't know as text."""
        return value.isoformat() if hasattr(value, "isoformat") else str(value)
