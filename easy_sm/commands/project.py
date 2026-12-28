"""init, env, build, push, dockerfile and skill."""

from importlib.resources import files
from pathlib import Path
from typing import Annotated, Any

import typer

from easy_sm.commands.options import (
    DryRunFlag,
    FormatOption,
)
from easy_sm.config import SETTINGS
from easy_sm.errors import EasySmError, ImageError
from easy_sm.handler import HANDLED, Run
from easy_sm.image import Image
from easy_sm.output import Format, JsonOutput
from easy_sm.project import Project
from easy_sm.publishing import EcrPublisher, ImagePublisher

DOCKERFILE_HEADER = """\
# Made by `easy_sm dockerfile`. Saved as ./Dockerfile, easy_sm uses it instead of generating one
# (and includes it in the image tag). Keep WORKDIR /opt/app, COPY runtime/ and src/, the gunicorn
# install and the ENTRYPOINT, or train, serve and run break. Only pyproject.toml, uv.lock, src/ and
# runtime/ can be COPYed. Upgrades no longer reach a saved copy: `easy_sm dockerfile | diff - Dockerfile`.
"""
SKILL_PATH = Path(".claude/skills/easy_sm/SKILL.md")


def init(
    path: Annotated[Path, typer.Argument(help="Folder to create the project in")] = Path("."),
    name: Annotated[
        str | None, typer.Option("--name", help="App name (default: from the folder name)")
    ] = None,
) -> None:
    """Create a new project: easy_sm.toml, pyproject.toml, src/train.py, src/predict.py and sample data."""
    for file in Project.create(path, name):
        typer.echo(file)


def env(ctx: typer.Context, fmt: FormatOption = Format.table) -> None:
    """Show every setting, its value and where the value came from."""
    cli: Run = ctx.obj
    output = cli.use_format(fmt)
    project = cli.open_project()
    cfg = project.config
    rows: list[tuple[str, Any, str]] = []
    try:
        rows.append(("image", Image.of(project).tag, "computed"))
    except ImageError:
        rows.append(("image", None, "run 'easy_sm build'"))
    try:
        aws = cli.connect(cfg)
        if aws.credential_source is None:
            rows.append(("aws.account", None, "no AWS credentials found"))
        else:
            rows.append(("aws.account", aws.account, f"{aws.region}, credentials: {aws.credential_source}"))
    except HANDLED as e:
        rows.append(("aws.account", None, f"not available ({type(e).__name__})"))
    rows += [(key, *cfg.resolve(key)) for key in SETTINGS]
    output.show(
        {key: {"value": value, "source": source} for key, value, source in rows},
        [f"{key:<22} {'-' if value is None else str(value):<45} {source}" for key, value, source in rows],
    )


def build(ctx: typer.Context) -> None:
    """Build the project's Docker image (skipped if this exact image already exists) and print its tag."""
    cli: Run = ctx.obj
    typer.echo(EcrPublisher(cli.open_project(), cli.docker).build().tag)


def push(ctx: typer.Context, dry_run: DryRunFlag = False) -> None:
    """Build the image if needed, push it to ECR (skipped if already there) and print its URI."""
    cli: Run = ctx.obj
    project = cli.open_project()
    image = ImagePublisher.choose(dry_run, project, cli.docker).publish(cli.connect(project.config))
    if dry_run:
        JsonOutput().show({"command": "push", "dry_run": True, "image": image.plan})
        return
    typer.echo(image.uri)


def dockerfile_command(ctx: typer.Context) -> None:
    """Print the Dockerfile easy_sm generates for this project.

    Customise it with: easy_sm dockerfile > Dockerfile (then edit; delete the file to go back).
    After an upgrade, compare: easy_sm dockerfile | diff - Dockerfile
    """
    cli: Run = ctx.obj
    text = Image.dockerfile(cli.open_project().python_version)
    typer.echo(DOCKERFILE_HEADER + text, nl=False)


def skill(
    path: Annotated[Path, typer.Argument(help="Where to write it (default: .claude/skills/easy_sm/SKILL.md)")] = SKILL_PATH,
) -> None:
    """Write a SKILL.md that teaches coding agents (e.g. Claude Code) how to use easy_sm. Never overwrites."""
    if path.exists():
        raise EasySmError(f"Not overwriting {path}; delete it first to get this version's guide")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text((files("easy_sm") / "skill.md").read_text())
    typer.echo(path)
