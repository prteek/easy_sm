"""The easy_sm command line."""

import sys
from collections.abc import Callable
from importlib.resources import files
from pathlib import Path
from typing import Annotated, Any

import typer

from easy_sm import cloud, local
from easy_sm.aws import Aws, ResourceName, S3Path
from easy_sm.config import CONFIG_FILE, SETTINGS, Config
from easy_sm.containers import Container, RunContainer, ServeContainer, TrainContainer
from easy_sm.docker import Docker
from easy_sm.errors import EasySmError, ImageError, StillRunning, UsageError
from easy_sm.handler import HANDLED, ErrorHandlingGroup, Run
from easy_sm.image import Image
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


def run_cloud_job(
    project: Project,
    docker: Docker,
    aws: Aws,
    kind: str,
    make_request: Callable[[str, str, str], dict[str, Any]],
    no_wait: bool,
    quiet: bool,
    dry_run: bool = False,
) -> None:
    """Build and push the image, start the job, print its name, then follow it to the end."""
    role = project.config.get("aws.role")
    if not role:
        raise EasySmError("No IAM role: set [aws] role in easy_sm.toml or SAGEMAKER_ROLE")
    image = ImagePublisher.choose(dry_run, project, docker).publish(aws)
    name = str(ResourceName.for_job(image.tag, cloud.now()))
    request = make_request(name, image.uri, role)
    if dry_run:
        JsonOutput().show({"command": "train" if kind == "training" else "run", "dry_run": True,
                           "image": image.plan, "request": request})  # fmt: skip
        return
    cloud.start(aws, kind, request)
    typer.echo(name)  # stdout: just the job name, so $(easy_sm train) works
    if no_wait:
        return
    try:
        job = cloud.follow(aws, kind, name, show_logs=not quiet)
    except KeyboardInterrupt:
        raise StillRunning(
            f"Stopped following {name}; the job is still running.\n"
            f"Follow it again: easy_sm jobs logs {name} -f\nStop it: easy_sm jobs cancel {name}"
        ) from None
    if job["status"] != "Completed":
        raise EasySmError(f"{name} {job['status']}: {job['reason']}")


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
    seconds = cloud.parse_timeout(cfg.get("train.timeout", timeout))
    tags = cloud.training_tags(model, project.git_commit())

    def request(name: str, uri: str, role: str) -> dict[str, Any]:
        return cloud.training_job_request(
            name, uri, role, cfg.get("train.instance", instance), cfg.get("train.count", count),
            input_s3, output_s3, seconds, cfg.get("train.env"), tags,
        )  # fmt: skip

    run_cloud_job(project, docker, aws, "training", request, no_wait, quiet, dry_run)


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
    env_vars = {**(cfg.get("run.env") or {}), **local.parse_env(env_pairs or [])}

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

    seconds = cloud.parse_timeout(cfg.get("run.timeout", timeout))

    def request(name: str, uri: str, role: str) -> dict[str, Any]:
        return cloud.processing_job_request(
            name, uri, role, cfg.get("run.instance", instance), command, env_vars,
            cfg.get("run.input"), cfg.get("run.output"), seconds,
        )  # fmt: skip

    run_cloud_job(project, docker, connect(cfg), "processing", request, no_wait, quiet, dry_run)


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


def endpoint_name(cfg: Config, name: str | None) -> str:
    """NAME argument → [endpoint] name → app_name."""
    chosen = name or cfg.get("endpoint.name") or cfg.get("app_name")
    cloud.check_endpoint_name(chosen)
    return chosen


def single_deploy(
    project: Project, docker: Docker, aws: Aws, endpoint: str, role: str, latest: bool, model: str | None, job: str | None,
    tarball: str | None, instance: str | None, dry_run: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """(models, endpoint config, source) for one model: a job, the newest job, or an S3 tarball."""
    cfg = project.config
    if tarball:
        S3Path(tarball).require_data(aws, "Check the path; easy_sm jobs artifacts JOB prints a job's model")
        image = ImagePublisher.choose(dry_run, project, docker).publish(aws)
        image_uri, source = image.uri, {"tarball": tarball, **({"image": image.plan} if dry_run else {})}
        model_s3 = tarball
    else:
        if job:
            source_job = job
        elif model:
            source_job = cloud.latest_model_job(aws, cfg.get("app_name"), model)
        else:
            source_job = cloud.latest_job(aws, cfg.get("app_name"))
        model_s3, image_uri = cloud.job_source(aws, source_job)
        source = {"job": source_job}
        typer.echo(f"Deploying {source_job}", err=True)
    resource = str(ResourceName(endpoint, cloud.image_hash_of(image_uri), cloud.now()))
    config = cloud.endpoint_config_request(
        resource, resource, cfg.get("endpoint.instance", instance), cfg.get("endpoint.serverless"),
        cfg.get("endpoint.memory"), cfg.get("endpoint.concurrency"),
    )  # fmt: skip
    return [cloud.model_request(resource, image_uri, model_s3, role, cfg.get("endpoint.env"))], config, source


def variants_deploy(
    cfg: Config, aws: Aws, endpoint: str, role: str, instance: str | None
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """(models, endpoint config, source) for the [endpoint.variants] tables: one model per variant,
    each from its job or its model's newest completed job."""
    now = cloud.now()
    models, variants, source = [], [], {}
    for name, v in cfg.variants.items():
        job = v.job
        if job is None:
            assert v.model is not None  # VariantSpec allows exactly one of the two
            job = cloud.latest_model_job(aws, cfg.get("app_name"), v.model)
        model_s3, image_uri = cloud.job_source(aws, job)
        typer.echo(f"Variant {name}: {job}", err=True)
        model_name = str(ResourceName.for_variant(endpoint, name, cloud.image_hash_of(image_uri), now))
        models.append(cloud.model_request(model_name, image_uri, model_s3, role, cfg.get("endpoint.env")))
        variants.append({"name": name, "model": model_name, "weight": v.weight, "count": v.count,
                         "instance": v.instance or cfg.get("endpoint.instance", instance)})  # fmt: skip
        source[name] = {"job": job, "weight": v.weight}
    config_name = str(ResourceName(endpoint, cloud.image_hash_of(models[0]["PrimaryContainer"]["Image"]), now))
    return models, cloud.variants_config_request(config_name, variants), source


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
    if sum([latest, model is not None, job is not None, tarball is not None, variants]) != 1:
        raise UsageError("Choose exactly one of --latest, --model NAME, --job JOB, --tarball S3 or --variants")
    if model is not None and model.startswith("s3://"):
        raise EasySmError(f"--model takes a model name from easy_sm.toml since 3.0; for an S3 file use: --tarball {model}")
    project = open_project(ctx)
    cfg = project.config
    project.for_model(model)  # only checks the name
    if variants and not cfg.variants:
        raise EasySmError(f"No variants in {cfg.path.name}. Add one table per variant, e.g.\n"
                          '[endpoint.variants.control]\nmodel = "baseline"\nweight = 80')  # fmt: skip
    if variants and cfg.get("endpoint.serverless"):
        raise EasySmError("--variants needs instances: set endpoint.serverless = false (serverless endpoints take one model)")
    endpoint = endpoint_name(cfg, name)
    role = cfg.get("aws.role")
    if not role:
        raise EasySmError("No IAM role: set [aws] role in easy_sm.toml or SAGEMAKER_ROLE")
    aws = connect(cfg)
    if variants:
        models, config, source = variants_deploy(cfg, aws, endpoint, role, instance)
    else:
        models, config, source = single_deploy(
            project, ctx.obj.docker, aws, endpoint, role, latest, model, job, tarball, instance, dry_run
        )
    if dry_run:
        action = "update" if cloud.find_endpoint(aws, endpoint) else "create"
        JsonOutput().show({"command": "endpoints deploy", "dry_run": True, "endpoint": endpoint, "action": action,
                           "source": source, **({"models": models} if variants else {"model": models[0]}),
                           "endpoint_config": config})  # fmt: skip
        return
    cloud.deploy(aws, endpoint, models, config)
    desc = cloud.wait_for_endpoint(aws, endpoint, "deploying")
    problem = cloud.deploy_outcome(desc, config["EndpointConfigName"])
    if problem:
        raise EasySmError(f"{endpoint} {problem}")
    typer.echo(endpoint)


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
    weights = cloud.parse_weights(weight_pairs)
    cfg = open_project(ctx).config
    endpoint = endpoint_name(cfg, name)
    aws = connect(cfg)
    cloud.set_traffic(aws, endpoint, weights)
    desc = cloud.wait_for_endpoint(aws, endpoint)
    if desc["EndpointStatus"] != "InService":
        raise EasySmError(f"{endpoint} {desc['EndpointStatus']}: {desc.get('FailureReason', 'no reason given')}")
    typer.echo(endpoint)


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
    endpoint = endpoint_name(cfg, name)
    aws = connect(cfg)
    target = cloud.rollback(aws, endpoint)
    typer.echo(f"Rolling back to {target}", err=True)
    desc = cloud.wait_for_endpoint(aws, endpoint)
    problem = cloud.deploy_outcome(desc, target)
    if problem:
        raise EasySmError(f"{endpoint} {problem}")
    typer.echo(endpoint)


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
    body = local.request_body(data)
    if is_local:
        if variant:
            raise UsageError("--variant applies to SageMaker endpoints only: a local endpoint serves one model")
        status, response = local.invoke(port, body, content_type)
        if status != 200:
            raise EasySmError(f"HTTP {status}: {response.decode()}")
        typer.echo(response.decode())
        return
    cfg = open_project(ctx).config
    typer.echo(
        cloud.invoke_endpoint(connect(cfg), endpoint_name(cfg, name), body, content_type, variant).decode()
    )


@endpoints.command("ls")
def list_endpoints(ctx: typer.Context, fmt: FormatOption = Format.table) -> None:
    """List endpoints in this account and region, newest first: name, status, created."""
    output = use_format(ctx, fmt)
    cfg = open_project(ctx).config
    rows = cloud.list_endpoints(connect(cfg))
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
    details = cloud.endpoint_details(connect(cfg), endpoint_name(cfg, name))
    lines = cloud.describe_lines(details)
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
    cloud.check_endpoint_name(name)
    deleted = cloud.delete_endpoint(connect(cfg), name, delete_config)
    for item in deleted:
        typer.echo(f"deleted {item}")


JobArgument = Annotated[str, typer.Argument(help="Job name, e.g. from 'easy_sm jobs ls -q'")]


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
    rows = cloud.list_jobs(connect(cfg), cfg.get("app_name"), limit)
    table = [f"{r['name']:<42} {r['kind']:<6} {r['status']:<11} {r['created']:%Y-%m-%d %H:%M}  {r['duration']}"
             for r in rows]  # fmt: skip
    output.show(rows, [r["name"] for r in rows] if quiet else table)


@jobs.command()
def inspect(ctx: typer.Context, name: JobArgument, fmt: FormatOption = Format.table) -> None:
    """Show a job's status, instance, image, data locations, duration and failure reason."""
    output = use_format(ctx, fmt)
    aws = connect(open_project(ctx).config)
    kind, job = cloud.find_job(aws, name)
    tags = cloud.job_tags(aws, job["TrainingJobArn"]) if kind == "training" else {}
    lines = cloud.inspect_lines(kind, job, cloud.now(), tags)
    output.show(dict(lines), [f"{label:<10} {value}" for label, value in lines])


@jobs.command()
def logs(
    ctx: typer.Context,
    name: JobArgument,
    follow: Annotated[bool, typer.Option("--follow", "-f", help="Keep printing new lines until the job ends")] = False,
) -> None:
    """Print a job's log lines (stdout), as \\[host] message."""
    aws = connect(open_project(ctx).config)
    try:
        kind, _ = cloud.find_job(aws, name)
        if follow:
            cloud.follow(aws, kind, name, show_logs=True, log_out=sys.stdout)
        else:
            for line in cloud.new_log_lines(aws, kind, name, {}):
                typer.echo(line)
    except KeyboardInterrupt:
        raise typer.Exit(130) from None


@jobs.command()
def cancel(ctx: typer.Context, name: JobArgument) -> None:
    """Stop a running job. Prints the job name."""
    aws = connect(open_project(ctx).config)
    kind, job = cloud.find_job(aws, name)
    status = job["TrainingJobStatus" if kind == "training" else "ProcessingJobStatus"]
    if status != "InProgress":
        raise EasySmError(f"{name} is {status}; only InProgress jobs can be stopped")
    cloud.stop_job(aws, kind, name)
    typer.echo(name)


@jobs.command()
def artifacts(ctx: typer.Context, name: JobArgument) -> None:
    """Print the S3 path of a training job's model.tar.gz."""
    kind, job = cloud.find_job(connect(open_project(ctx).config), name)
    # SageMaker records a model path even for failed jobs, so the status decides, as for deploy.
    if kind != "training" or job["TrainingJobStatus"] != "Completed":
        raise EasySmError(f"{name} has no usable model: only completed training jobs do")
    typer.echo(job["ModelArtifacts"]["S3ModelArtifacts"])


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
