"""The easy_sm command line: puts the commands together. Each one lives in commands/."""

from pathlib import Path
from typing import Annotated

import typer

from easy_sm.commands import project, train
from easy_sm.commands.data import data
from easy_sm.commands.endpoints import endpoints
from easy_sm.commands.jobs import jobs
from easy_sm.config import CONFIG_FILE
from easy_sm.handler import ErrorHandlingGroup, Run

app = typer.Typer(
    help="Prototype SageMaker training, jobs and endpoints locally, then run the same commands in the cloud.",
    no_args_is_help=True,
    cls=ErrorHandlingGroup,
)


@app.callback()
def main(
    ctx: typer.Context,
    config_path: Annotated[
        Path, typer.Option("--config", help="Config file to use instead of ./easy_sm.toml")
    ] = Path(CONFIG_FILE),
) -> None:
    ctx.obj = Run(config_path)


# --help lists them in this order
app.command()(project.init)
app.command()(project.env)
app.command()(project.build)
app.command()(project.push)
app.command()(train.train)
app.command(context_settings={"allow_interspersed_args": False})(train.run)  # options after COMMAND are its own
app.command("dockerfile")(project.dockerfile_command)
app.command()(project.skill)
app.add_typer(endpoints, name="endpoints")
app.add_typer(jobs, name="jobs")
app.add_typer(data, name="data")


def cli() -> None:
    app()


if __name__ == "__main__":
    cli()
