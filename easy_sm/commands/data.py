"""The `data` commands."""

from pathlib import Path
from typing import Annotated

import typer

from easy_sm.aws import S3Path
from easy_sm.errors import EasySmError
from easy_sm.handler import Run

data = typer.Typer(help="Move data to S3.", no_args_is_help=True)


@data.command("upload")
def upload_data(
    ctx: typer.Context,
    local_dir: Annotated[Path, typer.Argument(help="Folder to upload")] = Path("data"),
    s3_path: Annotated[
        str | None, typer.Argument(help="S3 folder (default: train.input, then the default bucket)")
    ] = None,
) -> None:
    """Upload a folder to S3 (hidden files skipped). Prints the S3 folder."""
    cli: Run = ctx.obj
    project = cli.open_project()
    cfg = project.config
    folder = project.folder(local_dir)
    if not folder.is_dir():
        raise EasySmError(f"{folder} not found")
    aws = cli.connect(cfg)
    target = S3Path(s3_path or cfg.get("train.input") or S3Path.default(aws, cfg.get("app_name"), "data").uri)
    plan = target.upload_plan(folder)
    if not plan:
        raise EasySmError(f"{folder} has no files to upload")
    target.upload(aws, plan)
    typer.echo(target.uri)
