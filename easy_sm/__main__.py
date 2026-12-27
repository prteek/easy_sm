"""The easy_sm command line."""

import sys
from datetime import UTC, datetime
from importlib.resources import files
from pathlib import Path
from typing import Annotated, Any

import typer

from easy_sm.aws import Aws, S3Path
from easy_sm.config import CONFIG_FILE, SETTINGS, Config
from easy_sm.containers import Container, RunContainer, ServeContainer, TrainContainer
from easy_sm.deployment import DeploymentPlanner, ModelSource, VariantsDeployment
from easy_sm.docker import Docker
from easy_sm.endpoints import Endpoint, LocalEndpoint, PredictionTarget
from easy_sm.errors import EasySmError, ImageError, StillRunning, UsageError
from easy_sm.handler import HANDLED, ErrorHandlingGroup, Run
from easy_sm.image import Image
from easy_sm.jobs import (
    Job,
    JobLauncher,
    JobRepository,
    JobSpec,
    ProcessingSpec,
    TrainingSpec,
)
from easy_sm.output import Format, JsonOutput, Output
from easy_sm.project import Project
from easy_sm.publishing import EcrPublisher, ImagePublisher

app = typer.Typer(
    help="Prototype SageMaker training, jobs and endpoints locally, then run the same commands in the cloud.",
    no_args_is_help=True,
    cls=ErrorHandlingGroup,
)
endpoints = typer.Typer(help="Serve, call and manage endpoints.", no_args_is_help=True)
app.add_typer(endpoints, name="endpoints")
jobs = typer.Typer(help="List, inspect, follow and cancel training and processing jobs.", no_args_is_help=True)
app.add_typer(jobs, name="jobs")
data = typer.Typer(help="Move data to S3.", no_args_is_help=True)
app.add_typer(data, name="data")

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


@app.callback()
def main(
    ctx: typer.Context,
    config_path: Annotated[
        Path, typer.Option("--config", help="Config file to use instead of ./easy_sm.toml")
    ] = Path(CONFIG_FILE),
) -> None:
    ctx.obj = Run(config_path)


def use_format(ctx: typer.Context, fmt: Format) -> Output:
    """Use this format for the command's result and for any error after this point."""
    ctx.obj.output = Output.for_format(fmt)
    return ctx.obj.output


def open_project(ctx: typer.Context) -> Project:
    """The project whose config file --config chose."""
    return Project.open(ctx.obj.config_path)


def connect(cfg: Config) -> Aws:
    return Aws.connect(cfg.get("aws.region"))


def run_or_exit(container: Container, docker: Docker) -> None:
    """Run a container; exit with its exit code if that isn't 0."""
    code = container.run(docker)
    if code != 0:
        raise typer.Exit(code)


@app.command()
def init(
    path: Annotated[Path, typer.Argument(help="Folder to create the project in")] = Path("."),
    name: Annotated[
        str | None, typer.Option("--name", help="App name (default: from the folder name)")
    ] = None,
) -> None:
    """Create a new project: easy_sm.toml, pyproject.toml, src/train.py, src/predict.py and sample data."""
    for file in Project.create(path, name):
        typer.echo(file)


@app.command()
def env(ctx: typer.Context, fmt: FormatOption = Format.table) -> None:
    """Show every setting, its value and where the value came from."""
    output = use_format(ctx, fmt)
    project = open_project(ctx)
    cfg = project.config
    rows: list[tuple[str, Any, str]] = []
    try:
        rows.append(("image", Image.of(project).tag, "computed"))
    except ImageError:
        rows.append(("image", None, "run 'easy_sm build'"))
    try:
        aws = connect(cfg)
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


@app.command()
def build(ctx: typer.Context) -> None:
    """Build the project's Docker image (skipped if this exact image already exists) and print its tag."""
    typer.echo(EcrPublisher(open_project(ctx), ctx.obj.docker).build().tag)


@app.command()
def push(ctx: typer.Context, dry_run: DryRunFlag = False) -> None:
    """Build the image if needed, push it to ECR (skipped if already there) and print its URI."""
    project = open_project(ctx)
    image = ImagePublisher.choose(dry_run, project, ctx.obj.docker).publish(connect(project.config))
    if dry_run:
        JsonOutput().show({"command": "push", "dry_run": True, "image": image.plan})
        return
    typer.echo(image.uri)


def reject_cloud_options(**options: object) -> None:
    """--local runs in Docker on this machine, so SageMaker-only options make no sense."""
    given = [name for name, value in options.items() if value not in (None, False)]
    if given:
        raise UsageError(f"{', '.join(given)} only apply to SageMaker jobs, not --local")


def required_role(cfg: Config) -> str:
    role = cfg.get("aws.role")
    if not role:
        raise EasySmError("No IAM role: set [aws] role in easy_sm.toml or SAGEMAKER_ROLE")
    return role


def launch(
    spec: JobSpec, project: Project, docker: Docker, aws: Aws, no_wait: bool, quiet: bool, dry_run: bool
) -> None:
    """Start the job, print its name, then follow it to the end; with --dry-run, print what would be sent."""
    role = required_role(project.config)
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


def s3_default(aws: Aws, cfg: Config, folder: str, create: bool = True) -> str:
    """s3://sagemaker-<region>-<account>/<app>/<folder>, creating the bucket if needed (not for --dry-run)."""
    path = S3Path(f"s3://{aws.default_bucket}/{cfg.get('app_name')}/{folder}")
    if create:
        path.ensure_bucket(aws)
    return path.uri


@app.command()
def train(
    ctx: typer.Context,
    is_local: LocalFlag = False,
    input_path: Annotated[
        str | None,
        typer.Option("--input", help="Training data: S3 folder, or a local folder with --local (default data/)"),
    ] = None,
    output: Annotated[str | None, typer.Option("--output", help="S3 folder for the model")] = None,
    instance: InstanceOption = None,
    count: Annotated[int | None, typer.Option("--count", help="Number of instances")] = None,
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
    project, docker = open_project(ctx).for_model(model), ctx.obj.docker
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
        run_or_exit(container, docker)
        typer.echo(container.model_dir)
        return

    aws = connect(cfg)
    input_s3 = cfg.get("train.input", input_path) or s3_default(aws, cfg, "data", create=not dry_run)
    output_s3 = cfg.get("train.output", output) or s3_default(aws, cfg, "models", create=not dry_run)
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


@app.command(context_settings={"allow_interspersed_args": False})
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
    project, docker = open_project(ctx), ctx.obj.docker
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
        run_or_exit(container, docker)
        return

    spec = ProcessingSpec(
        instance=cfg.get("run.instance", instance),
        program=command,
        input=cfg.get("run.input"),
        output=cfg.get("run.output"),
        timeout=JobSpec.parse_timeout(cfg.get("run.timeout", timeout)),
        env=env_vars,
    )
    launch(spec, project, docker, connect(cfg), no_wait, quiet, dry_run)


@endpoints.command()
def serve(
    ctx: typer.Context, is_local: LocalFlag = False, port: PortOption = 8080, model: ModelOption = None
) -> None:
    """Serve the model trained with 'train --local' on 127.0.0.1. Ctrl-C stops it."""
    if not is_local:
        raise UsageError("serve only runs locally: use 'easy_sm endpoints serve --local'")
    project, docker = open_project(ctx), ctx.obj.docker
    cfg = project.config
    project.for_model(model)  # only checks the name: serving uses [endpoint], not [train]
    project.make_local_dirs(model)
    model_dir = project.model_dir(model)
    if not any(model_dir.iterdir()):
        train_cmd = "easy_sm train --local" + (f" --model {model}" if model else "")
        raise EasySmError(f"{model_dir} is empty. Run '{train_cmd}' first.")
    tag = EcrPublisher(project, docker).build().tag
    typer.echo(f"Serving {tag} on http://127.0.0.1:{port} (Ctrl-C to stop)", err=True)
    try:
        container = ServeContainer(
            tag=tag,
            env=cfg.get("endpoint.env") or {},
            credentials=Aws.container_credentials(cfg.get("aws.region")),
            model_dir=model_dir,
            port=port,
        )
        run_or_exit(container, docker)
    except KeyboardInterrupt:
        pass  # Ctrl-C also reaches docker, which stops the container


def endpoint_of(cfg: Config, name: str | None, aws: Aws) -> Endpoint:
    """NAME argument → [endpoint] name → app_name."""
    return Endpoint(aws, name or cfg.get("endpoint.name") or cfg.get("app_name"))


@endpoints.command()
def deploy(
    ctx: typer.Context,
    name: Annotated[str | None, typer.Argument(help="Endpoint name (default: \\[endpoint] name, then app_name)")] = None,
    latest: Annotated[bool, typer.Option("--latest", help="Deploy the newest completed training job")] = False,
    model: Annotated[
        str | None, typer.Option("--model", help="Deploy the newest completed training job of \\[models.NAME]")
    ] = None,
    job: Annotated[str | None, typer.Option("--job", help="Deploy this training job's model and image")] = None,
    tarball: Annotated[
        str | None,
        typer.Option("--tarball", help="Deploy this S3 model.tar.gz with the CURRENT code (builds and pushes)"),
    ] = None,
    variants: Annotated[
        bool, typer.Option("--variants", help="Deploy the \\[endpoint.variants.NAME] tables: several models, weighted")
    ] = False,
    instance: InstanceOption = None,
    dry_run: DryRunFlag = False,
) -> None:
    """Deploy a model, or several weighted variants, to a SageMaker endpoint, or update the endpoint if it exists.

    Prints the endpoint name once it is in service on the new config; exits 1 if it fails or rolls back.
    """
    source = ModelSource.from_options(latest, model, job, tarball, variants)
    project = open_project(ctx)
    cfg = project.config
    project.for_model(model)  # only checks the name
    if variants:
        VariantsDeployment.check_config(cfg)
    aws = connect(cfg)
    endpoint = endpoint_of(cfg, name, aws)
    publisher = ImagePublisher.choose(dry_run, project, ctx.obj.docker)
    planner = DeploymentPlanner(aws, project, publisher, endpoint.name, required_role(cfg))
    deployment = planner.single(source, instance) if source else planner.variants(instance)
    if dry_run:
        action = "update" if endpoint.find() else "create"
        JsonOutput().show({"command": "endpoints deploy", "dry_run": True, "endpoint": endpoint.name,
                           "action": action, **deployment.plan()})  # fmt: skip
        return
    endpoint.deploy(deployment)
    endpoint.wait_until_serving(deployment.config_name, doing="deploying")
    typer.echo(endpoint.name)


@endpoints.command()
def traffic(
    ctx: typer.Context,
    name: Annotated[str | None, typer.Argument(help="Endpoint name (default: \\[endpoint] name, then app_name)")] = None,
    weight_pairs: Annotated[
        list[str] | None, typer.Option("--weight", help="Variant weight NAME=NUMBER (repeatable), e.g. control=50")
    ] = None,
) -> None:
    """Change how requests are split between an endpoint's variants. No new instances are started.

    Variants not named keep their weight. Prints the endpoint name once it is in service again.
    """
    if not weight_pairs:
        raise UsageError("Give at least one --weight NAME=NUMBER, e.g. --weight control=50 --weight treatment=50")
    weights = Endpoint.parse_weights(weight_pairs)
    cfg = open_project(ctx).config
    endpoint = endpoint_of(cfg, name, connect(cfg))
    endpoint.set_traffic(weights)
    endpoint.wait_until_serving()
    typer.echo(endpoint.name)


@endpoints.command()
def rollback(
    ctx: typer.Context,
    name: Annotated[str | None, typer.Argument(help="Endpoint name (default: \\[endpoint] name, then app_name)")] = None,
) -> None:
    """Put an endpoint back on the config it had before its last deploy.

    Weights changed with 'endpoints traffic' are not kept: the earlier config's own weights apply.
    Prints the endpoint name once it is in service on that config.
    """
    cfg = open_project(ctx).config
    endpoint = endpoint_of(cfg, name, connect(cfg))
    target = endpoint.rollback()
    typer.echo(f"Rolling back to {target}", err=True)
    endpoint.wait_until_serving(target)
    typer.echo(endpoint.name)


@endpoints.command()
def invoke(
    ctx: typer.Context,
    name: Annotated[str | None, typer.Argument(help="Endpoint name (default: \\[endpoint] name, then app_name)")] = None,
    is_local: LocalFlag = False,
    data: Annotated[
        str, typer.Option("--data", "-d", help="Request body, or @file to send a file")
    ] = "",
    content_type: Annotated[
        str, typer.Option("--content-type", help="application/json or text/csv")
    ] = "application/json",
    port: PortOption = 8080,
    variant: Annotated[
        str | None, typer.Option("--variant", help="Send to this variant of the endpoint instead of by weight")
    ] = None,
) -> None:
    """Send one prediction request and print the response."""
    body = PredictionTarget.read_body(data)
    target: PredictionTarget
    if is_local:
        target = LocalEndpoint(port)
    else:
        cfg = open_project(ctx).config
        target = endpoint_of(cfg, name, connect(cfg))
    typer.echo(target.invoke(body, content_type, variant).decode())


@endpoints.command("ls")
def list_endpoints(ctx: typer.Context, fmt: FormatOption = Format.table) -> None:
    """List endpoints in this account and region, newest first: name, status, created."""
    output = use_format(ctx, fmt)
    cfg = open_project(ctx).config
    rows = Endpoint.summaries(connect(cfg))
    output.show(
        [{"name": r["EndpointName"], "status": r["EndpointStatus"], "created": r["CreationTime"]} for r in rows],
        [f"{r['EndpointName']:<40} {r['EndpointStatus']:<14} {r['CreationTime']:%Y-%m-%d %H:%M}" for r in rows],
    )


@endpoints.command()
def describe(
    ctx: typer.Context,
    name: Annotated[str | None, typer.Argument(help="Endpoint name (default: \\[endpoint] name, then app_name)")] = None,
    fmt: FormatOption = Format.table,
) -> None:
    """Show an endpoint's status, size, model data and image."""
    output = use_format(ctx, fmt)
    cfg = open_project(ctx).config
    lines = endpoint_of(cfg, name, connect(cfg)).details().lines()
    width = max(len(label) for label, _ in lines)  # per-variant labels such as 'treatment model data' are long
    output.show(dict(lines), [f"{label:<{width}}  {value}" for label, value in lines])


@endpoints.command()
def delete(
    ctx: typer.Context,
    name: Annotated[str, typer.Argument(help="Endpoint to delete (always named explicitly)")],
    delete_config: Annotated[
        bool, typer.Option("--delete-config", help="Also delete the endpoint's current config")
    ] = False,
) -> None:
    """Delete an endpoint. Models and older configs are kept; nothing else is removed."""
    cfg = open_project(ctx).config
    # Not endpoint_of(): an empty name must be an error here, not the default endpoint.
    deleted = Endpoint(connect(cfg), name).delete(delete_config)
    for item in deleted:
        typer.echo(f"deleted {item}")


JobArgument = Annotated[str, typer.Argument(help="Job name, e.g. from 'easy_sm jobs ls -q'")]


def find_job(ctx: typer.Context, name: str) -> Job:
    cfg = open_project(ctx).config
    return JobRepository(connect(cfg), cfg.get("app_name")).find(name)


@jobs.command("ls")
def list_jobs(
    ctx: typer.Context,
    limit: Annotated[int, typer.Option("-n", help="How many jobs to show")] = 10,
    quiet: Annotated[bool, typer.Option("--quiet", "-q", help="Print job names only")] = False,
    fmt: FormatOption = Format.table,
) -> None:
    """This app's training and processing jobs, newest first: name, kind, status, created, duration."""
    output = use_format(ctx, fmt)
    cfg = open_project(ctx).config
    now = datetime.now(UTC)
    rows = [job.row(now) for job in JobRepository(connect(cfg), cfg.get("app_name")).recent(limit)]
    table = [f"{r['name']:<42} {r['kind']:<6} {r['status']:<11} {r['created']:%Y-%m-%d %H:%M}  {r['duration']}"
             for r in rows]  # fmt: skip
    output.show(rows, [r["name"] for r in rows] if quiet else table)


@jobs.command()
def inspect(ctx: typer.Context, name: JobArgument, fmt: FormatOption = Format.table) -> None:
    """Show a job's status, instance, image, data locations, duration and failure reason."""
    output = use_format(ctx, fmt)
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


@data.command("upload")
def upload_data(
    ctx: typer.Context,
    local_dir: Annotated[Path, typer.Argument(help="Folder to upload")] = Path("data"),
    s3_path: Annotated[
        str | None, typer.Argument(help="S3 folder (default: train.input, then the default bucket)")
    ] = None,
) -> None:
    """Upload a folder to S3 (hidden files skipped). Prints the S3 folder."""
    project = open_project(ctx)
    cfg = project.config
    folder = project.folder(local_dir)
    if not folder.is_dir():
        raise EasySmError(f"{folder} not found")
    aws = connect(cfg)
    target = S3Path(s3_path or cfg.get("train.input") or s3_default(aws, cfg, "data"))
    plan = target.upload_plan(folder)
    if not plan:
        raise EasySmError(f"{folder} has no files to upload")
    target.upload(aws, plan)
    typer.echo(target.uri)


DOCKERFILE_HEADER = """\
# Made by `easy_sm dockerfile`. Saved as ./Dockerfile, easy_sm uses it instead of generating one
# (and includes it in the image tag). Keep WORKDIR /opt/app, COPY runtime/ and src/, the gunicorn
# install and the ENTRYPOINT, or train, serve and run break. Only pyproject.toml, uv.lock, src/ and
# runtime/ can be COPYed. Upgrades no longer reach a saved copy: `easy_sm dockerfile | diff - Dockerfile`.
"""


@app.command("dockerfile")
def dockerfile_command(ctx: typer.Context) -> None:
    """Print the Dockerfile easy_sm generates for this project.

    Customise it with: easy_sm dockerfile > Dockerfile (then edit; delete the file to go back).
    After an upgrade, compare: easy_sm dockerfile | diff - Dockerfile
    """
    text = Image.dockerfile(open_project(ctx).python_version)
    typer.echo(DOCKERFILE_HEADER + text, nl=False)


SKILL_PATH = Path(".claude/skills/easy_sm/SKILL.md")


@app.command()
def skill(
    path: Annotated[Path, typer.Argument(help="Where to write it (default: .claude/skills/easy_sm/SKILL.md)")] = SKILL_PATH,
) -> None:
    """Write a SKILL.md that teaches coding agents (e.g. Claude Code) how to use easy_sm. Never overwrites."""
    if path.exists():
        raise EasySmError(f"Not overwriting {path}; delete it first to get this version's guide")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text((files("easy_sm") / "skill.md").read_text())
    typer.echo(path)


def cli() -> None:
    app()


if __name__ == "__main__":
    cli()
