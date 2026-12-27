"""One place that turns errors into a message and an exit code, for every command."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import typer
from botocore.exceptions import BotoCoreError, ClientError
from typer.core import TyperGroup

from easy_sm.config import CONFIG_FILE
from easy_sm.docker import Docker
from easy_sm.errors import EasySmError
from easy_sm.output import Output, TableOutput

# Errors that end a command with a message. Anything else is a bug and keeps its traceback.
HANDLED = (EasySmError, ValueError, ClientError, BotoCoreError)


@dataclass
class Run:
    """What one run of the command line shares between the root and its command (Typer's ctx.obj)."""

    config_path: Path = Path(CONFIG_FILE)
    output: Output = field(default_factory=TableOutput)
    docker: Docker = field(default_factory=Docker)


class ErrorHandlingGroup(TyperGroup):
    """The root command group. Every command, nested ones too, runs inside its invoke()."""

    def invoke(self, ctx: Any) -> Any:
        try:
            return super().invoke(ctx)
        except HANDLED as e:
            code = e.exit_code if isinstance(e, EasySmError) else 1
            ctx.obj.output.error(str(e), code)
            raise typer.Exit(code) from e
