"""Options that several commands share."""

from typing import Annotated

import typer

from easy_sm.output import Format

LocalFlag = Annotated[bool, typer.Option("--local", help="Run in local Docker instead of SageMaker")]
PortOption = Annotated[int, typer.Option("--port", help="Local port of the endpoint")]
InstanceOption = Annotated[str | None, typer.Option("--instance", help="SageMaker instance type, e.g. ml.m5.large")]
TimeoutOption = Annotated[str | None, typer.Option("--timeout", help="Stop the job after this long, e.g. 90m, 2h")]
NoWaitFlag = Annotated[bool, typer.Option("--no-wait", help="Print the job name and return without waiting")]
QuietFlag = Annotated[bool, typer.Option("--quiet", "-q", help="Wait without printing logs")]
ModelOption = Annotated[
    str | None, typer.Option("--model", help="Model from a \\[models.NAME] table in easy_sm.toml")
]
DryRunFlag = Annotated[
    bool, typer.Option("--dry-run", help="Print what would be sent, as JSON, and change nothing")
]
FormatOption = Annotated[Format, typer.Option("--format", help="table for people, json for scripts and agents")]
