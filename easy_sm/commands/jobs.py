"""The `jobs` commands."""

import sys
from datetime import UTC, datetime
from typing import Annotated

import typer

from easy_sm.commands.options import (
    FormatOption,
)
from easy_sm.handler import Run
from easy_sm.jobs import (
    Job,
    JobRepository,
)
from easy_sm.output import Format

jobs = typer.Typer(help="List, inspect, follow and cancel training and processing jobs.", no_args_is_help=True)

JobArgument = Annotated[str, typer.Argument(help="Job name, e.g. from 'easy_sm jobs ls -q'")]


def find_job(ctx: typer.Context, name: str) -> Job:
    cli: Run = ctx.obj
    cfg = cli.open_project().config
    return JobRepository(cli.connect(cfg), cfg.get("app_name")).find(name)


@jobs.command("ls")
def list_jobs(
    ctx: typer.Context,
    limit: Annotated[int, typer.Option("-n", help="How many jobs to show")] = 10,
    quiet: Annotated[bool, typer.Option("--quiet", "-q", help="Print job names only")] = False,
    fmt: FormatOption = Format.table,
) -> None:
    """This app's training and processing jobs, newest first: name, kind, status, created, duration."""
    cli: Run = ctx.obj
    output = cli.use_format(fmt)
    cfg = cli.open_project().config
    now = datetime.now(UTC)
    rows = [job.row(now) for job in JobRepository(cli.connect(cfg), cfg.get("app_name")).recent(limit)]
    table = [f"{r['name']:<42} {r['kind']:<6} {r['status']:<11} {r['created']:%Y-%m-%d %H:%M}  {r['duration']}"
             for r in rows]  # fmt: skip
    output.show(rows, [r["name"] for r in rows] if quiet else table)


@jobs.command()
def inspect(ctx: typer.Context, name: JobArgument, fmt: FormatOption = Format.table) -> None:
    """Show a job's status, instance, image, data locations, duration and failure reason."""
    cli: Run = ctx.obj
    output = cli.use_format(fmt)
    job = find_job(ctx, name)
    lines = job.inspect_lines(datetime.now(UTC), job.tags())
    output.show(dict(lines), [f"{label:<10} {value}" for label, value in lines])


@jobs.command()
def logs(
    ctx: typer.Context,
    name: JobArgument,
    follow: Annotated[bool, typer.Option("--follow", "-f", help="Keep printing new lines until the job ends")] = False,
) -> None:
    """Print a job's log lines (stdout), as \\[host] message."""
    job = find_job(ctx, name)
    if follow:
        job.follow(show_logs=True, log_out=sys.stdout)
    else:
        for line in job.new_log_lines({}):
            typer.echo(line)


@jobs.command()
def cancel(ctx: typer.Context, name: JobArgument) -> None:
    """Stop a running job. Prints the job name."""
    find_job(ctx, name).stop()
    typer.echo(name)


@jobs.command()
def artifacts(ctx: typer.Context, name: JobArgument) -> None:
    """Print the S3 path of a training job's model.tar.gz."""
    typer.echo(find_job(ctx, name).model_data)
