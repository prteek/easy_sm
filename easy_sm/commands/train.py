"""train and run: in SageMaker, or in local Docker with --local."""

from typing import Annotated

import typer

from easy_sm.aws import Aws, S3Path
from easy_sm.commands.options import (
    DryRunFlag,
    InstanceOption,
    LocalFlag,
    ModelOption,
    NoWaitFlag,
    QuietFlag,
    TimeoutOption,
)
from easy_sm.containers import RunContainer, TrainContainer
from easy_sm.docker import Docker
from easy_sm.errors import EasySmError, StillRunning, UsageError
from easy_sm.handler import Run
from easy_sm.jobs import (
    JobLauncher,
    JobSpec,
    ProcessingSpec,
    TrainingSpec,
)
from easy_sm.output import JsonOutput
from easy_sm.project import Project
from easy_sm.publishing import ImagePublisher


def reject_cloud_options(**options: object) -> None:
    """--local runs in Docker on this machine, so SageMaker-only options make no sense."""
    given = [name for name, value in options.items() if value not in (None, False)]
    if given:
        raise UsageError(f"{', '.join(given)} only apply to SageMaker jobs, not --local")


def launch(
    spec: JobSpec, project: Project, docker: Docker, aws: Aws, no_wait: bool, quiet: bool, dry_run: bool
) -> None:
    """Start the job, print its name, then follow it to the end; with --dry-run, print what would be sent."""
    role = project.config.required_role()
    launcher = JobLauncher(aws, ImagePublisher.choose(dry_run, project, docker), role)
    prepared = launcher.prepare(spec)
    if dry_run:
        JsonOutput().show({"command": spec.job_class.kind, "dry_run": True,
                           "image": prepared.image.plan, "request": prepared.request})  # fmt: skip
        return
    job = launcher.start(prepared)
    typer.echo(job.name)  # stdout: just the job name, so $(easy_sm train) works
    if no_wait:
        return
    try:
        job.follow(show_logs=not quiet)
    except KeyboardInterrupt:
        raise StillRunning(
            f"Stopped following {job.name}; the job is still running.\n"
            f"Follow it again: easy_sm jobs logs {job.name} -f\nStop it: easy_sm jobs cancel {job.name}"
        ) from None
    job.require_completed()


def train(
    ctx: typer.Context,
    is_local: LocalFlag = False,
    input_path: Annotated[
        str | None,
        typer.Option("--input", help="Training data: S3 folder, or a local folder with --local (default data/)"),
    ] = None,
    output: Annotated[str | None, typer.Option("--output", help="S3 folder for the model")] = None,
    instance: InstanceOption = None,
    count: Annotated[
        int | None,
        typer.Option("--count", help="Number of instances; each gets all the data and runs the same train()"),
    ] = None,
    timeout: TimeoutOption = None,
    model: ModelOption = None,
    no_wait: NoWaitFlag = False,
    quiet: QuietFlag = False,
    dry_run: DryRunFlag = False,
) -> None:
    """Train a model: calls train() in src/train.py.

    With --model NAME, \\[models.NAME] overrides \\[train] and the container gets EASY_SM_MODEL=NAME.
    On SageMaker, prints the job name and streams the logs. With --local, prints the model folder.
    """
    cli: Run = ctx.obj
    project, docker = cli.open_project().for_model(model), cli.docker
    cfg = project.config
    if is_local:
        reject_cloud_options(
            output=output, instance=instance, count=count, timeout=timeout, no_wait=no_wait, quiet=quiet
        )
        data_dir = project.folder(input_path or "data")
        if not data_dir.is_dir():
            raise EasySmError(f"{data_dir} not found")
        image = ImagePublisher.choose(dry_run, project, docker).build()
        container = TrainContainer(
            tag=image.tag,
            env=cfg.get("train.env") or {},
            credentials=Aws.container_credentials(cfg.get("aws.region")),
            data_dir=data_dir,
            model_dir=project.model_dir(model),
            output_dir=project.output_dir,
        )
        if dry_run:
            JsonOutput().show({"command": "train --local", "dry_run": True, "image": image.plan,
                               "docker": container.command()})  # fmt: skip
            return
        project.make_local_dirs(model)
        project.empty_model_dir(model)
        cli.run_container(container)
        typer.echo(container.model_dir)
        return

    aws = cli.connect(cfg)
    app, create = cfg.get("app_name"), not dry_run
    input_s3 = cfg.get("train.input", input_path) or S3Path.default(aws, app, "data", create).uri
    output_s3 = cfg.get("train.output", output) or S3Path.default(aws, app, "models", create).uri
    S3Path(input_s3).require_data(aws, f"Upload it first: easy_sm data upload data {input_s3}")
    spec = TrainingSpec(
        instance=cfg.get("train.instance", instance),
        count=cfg.get("train.count", count),
        input=input_s3,
        output=output_s3,
        timeout=JobSpec.parse_timeout(cfg.get("train.timeout", timeout)),
        env=cfg.get("train.env") or {},
        tags=TrainingSpec.lineage_tags(model, project.git_commit()),
    )
    launch(spec, project, docker, aws, no_wait, quiet, dry_run)


def run(
    ctx: typer.Context,
    command: Annotated[
        list[str], typer.Argument(help="Command to run from src/, e.g. clean.py --date 2026-11-01")
    ],
    is_local: LocalFlag = False,
    env_pairs: Annotated[
        list[str] | None, typer.Option("--env", help="Environment variable KEY=VALUE (repeatable)")
    ] = None,
    instance: InstanceOption = None,
    timeout: TimeoutOption = None,
    no_wait: NoWaitFlag = False,
    quiet: QuietFlag = False,
    dry_run: DryRunFlag = False,
) -> None:
    """Run any command from src/ in the project's image. A .py file runs with python.

    easy_sm options go before the command; everything after it is passed to the command.
    """
    cli: Run = ctx.obj
    project, docker = cli.open_project(), cli.docker
    cfg = project.config
    project.check_script(command)
    env_vars = {**(cfg.get("run.env") or {}), **ProcessingSpec.parse_env(env_pairs or [])}

    if is_local:
        reject_cloud_options(instance=instance, timeout=timeout, no_wait=no_wait, quiet=quiet)
        image = ImagePublisher.choose(dry_run, project, docker).build()
        container = RunContainer(
            tag=image.tag,
            env=env_vars,
            credentials=Aws.container_credentials(cfg.get("aws.region")),
            data_dir=project.data_dir,
            output_dir=project.output_dir,
            program=command,
        )
        if dry_run:
            JsonOutput().show({"command": "run --local", "dry_run": True, "image": image.plan,
                               "docker": container.command()})  # fmt: skip
            return
        project.make_local_dirs()
        cli.run_container(container)
        return

    spec = ProcessingSpec(
        instance=cfg.get("run.instance", instance),
        program=command,
        input=cfg.get("run.input"),
        output=cfg.get("run.output"),
        timeout=JobSpec.parse_timeout(cfg.get("run.timeout", timeout)),
        env=env_vars,
    )
    launch(spec, project, docker, cli.connect(cfg), no_wait, quiet, dry_run)
