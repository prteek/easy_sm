"""One place that turns errors into a message and an exit code, for every command."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import typer
from botocore.exceptions import BotoCoreError, ClientError
from typer.core import TyperGroup

from easy_sm.aws import Aws
from easy_sm.config import CONFIG_FILE, Config
from easy_sm.containers import Container
from easy_sm.docker import Docker
from easy_sm.errors import EasySmError
from easy_sm.output import Format, Output, TableOutput
from easy_sm.project import Project

# Errors that end a command with a message. Anything else is a bug and keeps its traceback.
HANDLED = (EasySmError, ClientError, BotoCoreError)


@dataclass
class Run:
    """What one run of the command line shares between the root and its command (Typer's ctx.obj)."""

    config_path: Path = Path(CONFIG_FILE)
    output: Output = field(default_factory=TableOutput)
    docker: Docker = field(default_factory=Docker)

    def use_format(self, fmt: Format) -> Output:
        """Use this format for the command's result and for any error after this point."""
        self.output = Output.for_format(fmt)
        return self.output

    def open_project(self) -> Project:
        """The project whose config file --config chose."""
        return Project.open(self.config_path)

    def connect(self, config: Config) -> Aws:
        return Aws.connect(config.get("aws.region"))

    def run_container(self, container: Container) -> None:
        """Run a container; exit with its exit code if that isn't 0."""
        code = container.run(self.docker)
        if code != 0:
            raise typer.Exit(code)


class ErrorHandlingGroup(TyperGroup):
    """The root command group. Every command, nested ones too, runs inside its invoke()."""

    def invoke(self, ctx: Any) -> Any:
        try:
            return super().invoke(ctx)
        except HANDLED as e:
            code = e.exit_code if isinstance(e, EasySmError) else 1
            ctx.obj.output.error(str(e), code)
            raise typer.Exit(code) from e
