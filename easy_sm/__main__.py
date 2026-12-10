"""The easy_sm command line."""

import json
import sys
from collections.abc import Callable
from enum import Enum
from importlib.resources import files
from pathlib import Path
from typing import Annotated, Any, NoReturn

import typer
from botocore.exceptions import BotoCoreError, ClientError

from easy_sm import cloud, config, image, local
from easy_sm.cloud import CloudError
from easy_sm.config import CONFIG_FILE, SETTINGS, Config, ConfigError
from easy_sm.image import ImageError
from easy_sm.init import create_project

app = typer.Typer(
    help="Prototype SageMaker training, jobs and endpoints locally, then run the same commands in the cloud.",
    no_args_is_help=True,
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


class Format(str, Enum):
    table = "table"
    json = "json"


FormatOption = Annotated[Format, typer.Option("--format", help="table for people, json for scripts and agents")]
# Set by commands run with --format json, so errors come out as JSON too.
_json_errors = False

# Errors from AWS or our own checks that should end the command with a message, not a traceback.
AWS_ERRORS = (CloudError, ValueError, ClientError, BotoCoreError)


@app.callback()
def main(
    ctx: typer.Context,
    config_path: Annotated[
        Path, typer.Option("--config", help="Config file to use instead of ./easy_sm.toml")
    ] = Path(CONFIG_FILE),
) -> None:
    ctx.obj = config_path


def fail(message: str, code: int = 1) -> NoReturn:
    """Print the message on stderr (as JSON in --format json mode) and exit."""
    typer.echo(json.dumps({"error": message, "code": code}) if _json_errors else message, err=True)
    raise typer.Exit(code)


def use_format(fmt: Format) -> bool:
    """Remember the output format for errors; return True for JSON."""
    global _json_errors
    _json_errors = fmt is Format.json
    return _json_errors


def emit_json(data: Any) -> None:
    typer.echo(json.dumps(data, indent=2, default=lambda o: o.isoformat() if hasattr(o, "isoformat") else str(o)))


def load_config(ctx: typer.Context) -> Config:
    """Load the config file chosen by --config, or exit with the error."""
    try:
        return config.load(ctx.obj)
    except ConfigError as e:
        fail(str(e))


def model_config(cfg: Config, model: str | None) -> Config:
    """The config with [models.NAME] folded in, or unchanged without --model."""
    if model is None:
        return cfg
    try:
        return cfg.for_model(model)
    except ConfigError as e:
        fail(str(e))


def build_image(cfg: Config) -> str:
    """Build the image if the code changed; return its tag."""
    try:
        return image.build(cfg.path.parent, cfg.get("app_name"))
    except ImageError as e:
        fail(str(e))


def docker_or_exit(command: list[str], secrets: dict[str, str] | None = None) -> None:
    """Run a container; exit with its exit code if that isn't 0."""
    try:
        code = local.docker(command, secrets)
    except ImageError as e:
        fail(str(e))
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
    try:
        created = create_project(path, name)
    except ConfigError as e:
        fail(str(e))
    for file in created:
        typer.echo(file)


@app.command()
def env(ctx: typer.Context, fmt: FormatOption = Format.table) -> None:
    """Show every setting, its value and where the value came from."""
    as_json = use_format(fmt)
    cfg = load_config(ctx)
    rows: list[tuple[str, Any, str]] = []
    try:
        rows.append(("image", image.image_tag(cfg.path.parent, cfg.get("app_name")), "computed"))
    except ImageError:
        rows.append(("image", None, "run 'easy_sm build'"))
    try:
        s = cloud.session(cfg)
        found = s.get_credentials()
        if found is None:
            rows.append(("aws.account", None, "no AWS credentials found"))
        else:
            method = found.method
            via = f"{method}, profile {s.profile_name}" if method == "shared-credentials-file" else method
            rows.append(("aws.account", cloud.account_id(s), f"{s.region_name}, credentials: {via}"))
    except AWS_ERRORS as e:
        rows.append(("aws.account", None, f"not available ({type(e).__name__})"))
    rows += [(key, *cfg.resolve(key)) for key in SETTINGS]
    if as_json:
        emit_json({key: {"value": value, "source": source} for key, value, source in rows})
        return
    for key, value, source in rows:
        typer.echo(f"{key:<22} {'-' if value is None else str(value):<45} {source}")


@app.command()
def build(ctx: typer.Context) -> None:
    """Build the project's Docker image (skipped if this exact image already exists) and print its tag."""
    typer.echo(build_image(load_config(ctx)))


def image_plan(cfg: Config, s: Any = None, account: str | None = None) -> dict[str, Any]:
    """For --dry-run: the image tag the code would get, and whether build/push would happen.
    Read-only: never runs uv lock, docker build or docker push."""
    try:
        tag = image.image_tag(cfg.path.parent, cfg.get("app_name"))
    except ImageError as e:
        fail(f"{e} (--dry-run never runs uv lock; run 'uv lock' or 'easy_sm build' first)")
    exists = image.exists_locally(tag)
    plan: dict[str, Any] = {"tag": tag, "build": None if exists is None else not exists}
    if s is not None and account:
        plan["uri"] = cloud.ecr_uri(account, s.region_name, tag)
        plan["push"] = not cloud.in_ecr(s, tag)
    return plan


@app.command()
def push(ctx: typer.Context, dry_run: DryRunFlag = False) -> None:
    """Build the image if needed, push it to ECR (skipped if already there) and print its URI."""
    cfg = load_config(ctx)
    if dry_run:
        try:
            s = cloud.session(cfg)
            emit_json({"command": "push", "dry_run": True, "image": image_plan(cfg, s, cloud.account_id(s))})
        except AWS_ERRORS as e:
            fail(str(e))
        return
    tag = build_image(cfg)
    try:
        s = cloud.session(cfg)
        typer.echo(cloud.push(s, cloud.account_id(s), tag))
    except AWS_ERRORS as e:
        fail(str(e))


def reject_cloud_options(**options: object) -> None:
    """--local runs in Docker on this machine, so SageMaker-only options make no sense."""
    given = [name for name, value in options.items() if value not in (None, False)]
    if given:
        fail(f"{', '.join(given)} only apply to SageMaker jobs, not --local", 2)


def run_cloud_job(
    cfg: Config,
    kind: str,
    make_request: Callable[[str, str, str], dict[str, Any]],
    no_wait: bool,
    quiet: bool,
    dry_run: bool = False,
) -> None:
    """Build and push the image, start the job, print its name, then follow it to the end."""
    if dry_run:
        try:
            s = cloud.session(cfg)
            role = cfg.get("aws.role")
            if not role:
                fail("No IAM role: set [aws] role in easy_sm.toml or SAGEMAKER_ROLE")
            plan = image_plan(cfg, s, cloud.account_id(s))
            request = make_request(cloud.job_name(plan["tag"], cloud.now()), plan["uri"], role)
        except AWS_ERRORS as e:
            fail(str(e))
        emit_json({"command": "train" if kind == "training" else "run", "dry_run": True,
                   "image": plan, "request": request})  # fmt: skip
        return
    tag = build_image(cfg)
    try:
        s = cloud.session(cfg)
        role = cfg.get("aws.role")
        if not role:
            fail("No IAM role: set [aws] role in easy_sm.toml or SAGEMAKER_ROLE")
        uri = cloud.push(s, cloud.account_id(s), tag)
        name = cloud.job_name(tag, cloud.now())
        cloud.start(s, kind, make_request(name, uri, role))
    except AWS_ERRORS as e:
        fail(str(e))
    typer.echo(name)  # stdout: just the job name, so $(easy_sm train) works
    if no_wait:
        return
    try:
        job = cloud.follow(s, kind, name, show_logs=not quiet)
    except KeyboardInterrupt:
        fail(
            f"Stopped following {name}; the job is still running.\n"
            f"Follow it again: easy_sm jobs logs {name} -f\nStop it: easy_sm jobs cancel {name}",
            130,
        )
    if job["status"] != "Completed":
        fail(f"{name} {job['status']}: {job['reason']}")


def s3_default(cfg: Config, folder: str, create: bool = True) -> str:
    """s3://sagemaker-<region>-<account>/<app>/<folder>, creating the bucket if needed (not for --dry-run)."""
    s = cloud.session(cfg)
    bucket = cloud.default_bucket(cloud.account_id(s), s.region_name)
    if create:
        cloud.ensure_bucket(s, bucket)
    return f"s3://{bucket}/{cfg.get('app_name')}/{folder}"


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
    cfg = model_config(load_config(ctx), model)
    project = cfg.path.parent
    if is_local:
        reject_cloud_options(
            output=output, instance=instance, count=count, timeout=timeout, no_wait=no_wait, quiet=quiet
        )
        data_dir = Path(input_path or "data")
        data_dir = data_dir if data_dir.is_absolute() else project / data_dir
        if not data_dir.is_dir():
            fail(f"{data_dir} not found")
        if dry_run:
            plan = image_plan(cfg)
            model_dir, output_dir = local.local_paths(project, model)
            names = list(cloud.container_credentials(cfg.get("aws.region")))
            emit_json({"command": "train --local", "dry_run": True, "image": plan,
                       "docker": local.train_command(plan["tag"], data_dir, model_dir, output_dir, names,
                                                         cfg.get("train.env"))})  # fmt: skip
            return
        tag = build_image(cfg)
        model_dir, output_dir = local.local_dirs(project, model)
        local.empty(model_dir)
        secrets = cloud.container_credentials(cfg.get("aws.region"))
        command = local.train_command(tag, data_dir, model_dir, output_dir, list(secrets), cfg.get("train.env"))
        docker_or_exit(command, secrets)
        typer.echo(model_dir)
        return

    try:
        input_s3 = cfg.get("train.input", input_path) or s3_default(cfg, "data", create=not dry_run)
        output_s3 = cfg.get("train.output", output) or s3_default(cfg, "models", create=not dry_run)
        cloud.check_s3_has_data(cloud.session(cfg), input_s3, f"Upload it first: easy_sm data upload data {input_s3}")
        seconds = cloud.parse_timeout(cfg.get("train.timeout", timeout))
    except AWS_ERRORS as e:
        fail(str(e))
    tags = cloud.training_tags(model, image.git_commit(project, cfg.path.name))

    def request(name: str, uri: str, role: str) -> dict[str, Any]:
        return cloud.training_job_request(
            name, uri, role, cfg.get("train.instance", instance), cfg.get("train.count", count),
            input_s3, output_s3, seconds, cfg.get("train.env"), tags,
        )  # fmt: skip

    run_cloud_job(cfg, "training", request, no_wait, quiet, dry_run)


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
    cfg = load_config(ctx)
    project = cfg.path.parent
    try:
        local.check_script(project / "src", command)
        env_vars = {**(cfg.get("run.env") or {}), **local.parse_env(env_pairs or [])}
    except ValueError as e:
        fail(str(e))

    if is_local:
        reject_cloud_options(instance=instance, timeout=timeout, no_wait=no_wait, quiet=quiet)
        if dry_run:
            plan = image_plan(cfg)
            _, output_dir = local.local_paths(project)
            names = list(cloud.container_credentials(cfg.get("aws.region")))
            emit_json({"command": "run --local", "dry_run": True, "image": plan,
                       "docker": local.run_command(plan["tag"], project / "data", output_dir, env_vars, command,
                                                   names)})  # fmt: skip
            return
        tag = build_image(cfg)
        _, output_dir = local.local_dirs(project)
        secrets = cloud.container_credentials(cfg.get("aws.region"))
        docker_or_exit(local.run_command(tag, project / "data", output_dir, env_vars, command, list(secrets)), secrets)
        return

    try:
        seconds = cloud.parse_timeout(cfg.get("run.timeout", timeout))
    except ValueError as e:
        fail(str(e))

    def request(name: str, uri: str, role: str) -> dict[str, Any]:
        return cloud.processing_job_request(
            name, uri, role, cfg.get("run.instance", instance), command, env_vars,
            cfg.get("run.input"), cfg.get("run.output"), seconds,
        )  # fmt: skip

    run_cloud_job(cfg, "processing", request, no_wait, quiet, dry_run)


@endpoints.command()
def serve(
    ctx: typer.Context, is_local: LocalFlag = False, port: PortOption = 8080, model: ModelOption = None
) -> None:
    """Serve the model trained with 'train --local' on 127.0.0.1. Ctrl-C stops it."""
    if not is_local:
        fail("serve only runs locally: use 'easy_sm endpoints serve --local'", 2)
    cfg = load_config(ctx)
    model_config(cfg, model)  # only checks the name: serving uses [endpoint], not [train]
    model_dir, _ = local.local_dirs(cfg.path.parent, model)
    if not any(model_dir.iterdir()):
        train_cmd = "easy_sm train --local" + (f" --model {model}" if model else "")
        fail(f"{model_dir} is empty. Run '{train_cmd}' first.")
    tag = build_image(cfg)
    typer.echo(f"Serving {tag} on http://127.0.0.1:{port} (Ctrl-C to stop)", err=True)
    try:
        secrets = cloud.container_credentials(cfg.get("aws.region"))
        docker_or_exit(local.serve_command(tag, model_dir, port, list(secrets), cfg.get("endpoint.env")), secrets)
    except KeyboardInterrupt:
        pass  # Ctrl-C also reaches docker, which stops the container


def endpoint_name(cfg: Config, name: str | None) -> str:
    """NAME argument → [endpoint] name → app_name."""
    chosen = name or cfg.get("endpoint.name") or cfg.get("app_name")
    try:
        cloud.check_endpoint_name(chosen)
    except CloudError as e:
        fail(str(e))
    return chosen


def single_deploy(
    cfg: Config, s: Any, endpoint: str, role: str, latest: bool, model: str | None, job: str | None,
    tarball: str | None, instance: str | None, dry_run: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """(models, endpoint config, source) for one model: a job, the newest job, or an S3 tarball."""
    if tarball:
        cloud.check_s3_has_data(s, tarball, "Check the path; easy_sm jobs artifacts JOB prints a job's model")
        if dry_run:
            plan = image_plan(cfg, s, cloud.account_id(s))
            image_uri, source = plan["uri"], {"tarball": tarball, "image": plan}
        else:
            image_uri, source = cloud.push(s, cloud.account_id(s), build_image(cfg)), {"tarball": tarball}
        model_s3 = tarball
    else:
        if job:
            source_job = job
        elif model:
            source_job = cloud.latest_model_job(s, cfg.get("app_name"), model)
        else:
            source_job = cloud.latest_job(s, cfg.get("app_name"))
        model_s3, image_uri = cloud.job_source(s, source_job)
        source = {"job": source_job}
        typer.echo(f"Deploying {source_job}", err=True)
    resource = cloud.resource_name(endpoint, cloud.image_hash_of(image_uri), cloud.now())
    config = cloud.endpoint_config_request(
        resource, resource, cfg.get("endpoint.instance", instance), cfg.get("endpoint.serverless"),
        cfg.get("endpoint.memory"), cfg.get("endpoint.concurrency"),
    )  # fmt: skip
    return [cloud.model_request(resource, image_uri, model_s3, role, cfg.get("endpoint.env"))], config, source


def variants_deploy(
    cfg: Config, s: Any, endpoint: str, role: str, instance: str | None
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """(models, endpoint config, source) for the [endpoint.variants] tables: one model per variant,
    each from its job or its model's newest completed job."""
    now = cloud.now()
    models, variants, source = [], [], {}
    for name, v in cfg.variants.items():
        job = v.get("job") or cloud.latest_model_job(s, cfg.get("app_name"), v["model"])
        model_s3, image_uri = cloud.job_source(s, job)
        typer.echo(f"Variant {name}: {job}", err=True)
        model_name = cloud.variant_model_name(endpoint, name, cloud.image_hash_of(image_uri), now)
        models.append(cloud.model_request(model_name, image_uri, model_s3, role, cfg.get("endpoint.env")))
        variants.append({"name": name, "model": model_name, "weight": v["weight"], "count": v["count"],
                         "instance": v.get("instance") or cfg.get("endpoint.instance", instance)})  # fmt: skip
        source[name] = {"job": job, "weight": v["weight"]}
    config_name = cloud.resource_name(endpoint, cloud.image_hash_of(models[0]["PrimaryContainer"]["Image"]), now)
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
        fail("Choose exactly one of --latest, --model NAME, --job JOB, --tarball S3 or --variants", 2)
    if model is not None and model.startswith("s3://"):
        fail(f"--model takes a model name from easy_sm.toml since 3.0; for an S3 file use: --tarball {model}")
    cfg = load_config(ctx)
    model_config(cfg, model)
    if variants and not cfg.variants:
        fail(f"No variants in {cfg.path.name}. Add one table per variant, e.g.\n"
             '[endpoint.variants.control]\nmodel = "baseline"\nweight = 80')  # fmt: skip
    if variants and cfg.get("endpoint.serverless"):
        fail("--variants needs instances: set endpoint.serverless = false (serverless endpoints take one model)")
    endpoint = endpoint_name(cfg, name)
    role = cfg.get("aws.role")
    if not role:
        fail("No IAM role: set [aws] role in easy_sm.toml or SAGEMAKER_ROLE")
    try:
        s = cloud.session(cfg)
        if variants:
            models, config, source = variants_deploy(cfg, s, endpoint, role, instance)
        else:
            models, config, source = single_deploy(cfg, s, endpoint, role, latest, model, job, tarball, instance, dry_run)
        if dry_run:
            action = "update" if cloud.find_endpoint(s, endpoint) else "create"
            emit_json({"command": "endpoints deploy", "dry_run": True, "endpoint": endpoint, "action": action,
                       "source": source, **({"models": models} if variants else {"model": models[0]}),
                       "endpoint_config": config})  # fmt: skip
            return
        cloud.deploy(s, endpoint, models, config)
        desc = cloud.wait_for_endpoint(s, endpoint)
    except KeyboardInterrupt:
        fail(f"Stopped waiting; {endpoint} keeps deploying. Check it with: easy_sm endpoints describe {endpoint}", 130)
    except AWS_ERRORS as e:
        fail(str(e))
    problem = cloud.deploy_outcome(desc, config["EndpointConfigName"])
    if problem:
        fail(f"{endpoint} {problem}")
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
        fail("Give at least one --weight NAME=NUMBER, e.g. --weight control=50 --weight treatment=50", 2)
    try:
        weights = cloud.parse_weights(weight_pairs)
    except ValueError as e:
        fail(str(e), 2)
    cfg = load_config(ctx)
    endpoint = endpoint_name(cfg, name)
    try:
        s = cloud.session(cfg)
        cloud.set_traffic(s, endpoint, weights)
        desc = cloud.wait_for_endpoint(s, endpoint)
    except KeyboardInterrupt:
        fail(f"Stopped waiting; {endpoint} keeps updating. Check it with: easy_sm endpoints describe {endpoint}", 130)
    except AWS_ERRORS as e:
        fail(str(e))
    if desc["EndpointStatus"] != "InService":
        fail(f"{endpoint} {desc['EndpointStatus']}: {desc.get('FailureReason', 'no reason given')}")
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
    cfg = load_config(ctx)
    endpoint = endpoint_name(cfg, name)
    try:
        s = cloud.session(cfg)
        target = cloud.rollback(s, endpoint)
        typer.echo(f"Rolling back to {target}", err=True)
        desc = cloud.wait_for_endpoint(s, endpoint)
    except KeyboardInterrupt:
        fail(f"Stopped waiting; {endpoint} keeps updating. Check it with: easy_sm endpoints describe {endpoint}", 130)
    except AWS_ERRORS as e:
        fail(str(e))
    problem = cloud.deploy_outcome(desc, target)
    if problem:
        fail(f"{endpoint} {problem}")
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
    try:
        body = local.request_body(data)
    except OSError as e:
        fail(str(e))
    if is_local:
        if variant:
            fail("--variant applies to SageMaker endpoints only: a local endpoint serves one model", 2)
        try:
            status, response = local.invoke(port, body, content_type)
        except ImageError as e:
            fail(str(e))
        if status != 200:
            fail(f"HTTP {status}: {response.decode()}")
        typer.echo(response.decode())
        return
    cfg = load_config(ctx)
    try:
        typer.echo(
            cloud.invoke_endpoint(cloud.session(cfg), endpoint_name(cfg, name), body, content_type, variant).decode()
        )
    except AWS_ERRORS as e:
        fail(str(e))


@endpoints.command("ls")
def list_endpoints(ctx: typer.Context, fmt: FormatOption = Format.table) -> None:
    """List endpoints in this account and region, newest first: name, status, created."""
    as_json = use_format(fmt)
    cfg = load_config(ctx)
    try:
        rows = cloud.list_endpoints(cloud.session(cfg))
    except AWS_ERRORS as e:
        fail(str(e))
    if as_json:
        emit_json([{"name": r["EndpointName"], "status": r["EndpointStatus"], "created": r["CreationTime"]}
                   for r in rows])  # fmt: skip
        return
    for row in rows:
        typer.echo(f"{row['EndpointName']:<40} {row['EndpointStatus']:<14} {row['CreationTime']:%Y-%m-%d %H:%M}")


@endpoints.command()
def describe(
    ctx: typer.Context,
    name: Annotated[str | None, typer.Argument(help="Endpoint name (default: \\[endpoint] name, then app_name)")] = None,
    fmt: FormatOption = Format.table,
) -> None:
    """Show an endpoint's status, size, model data and image."""
    as_json = use_format(fmt)
    cfg = load_config(ctx)
    try:
        details = cloud.endpoint_details(cloud.session(cfg), endpoint_name(cfg, name))
    except AWS_ERRORS as e:
        fail(str(e))
    if as_json:
        emit_json(dict(cloud.describe_lines(details)))
        return
    lines = cloud.describe_lines(details)
    width = max(len(label) for label, _ in lines)  # per-variant labels such as 'treatment model data' are long
    for label, value in lines:
        typer.echo(f"{label:<{width}}  {value}")


@endpoints.command()
def delete(
    ctx: typer.Context,
    name: Annotated[str, typer.Argument(help="Endpoint to delete (always named explicitly)")],
    delete_config: Annotated[
        bool, typer.Option("--delete-config", help="Also delete the endpoint's current config")
    ] = False,
) -> None:
    """Delete an endpoint. Models and older configs are kept; nothing else is removed."""
    cfg = load_config(ctx)
    try:
        cloud.check_endpoint_name(name)
        deleted = cloud.delete_endpoint(cloud.session(cfg), name, delete_config)
    except AWS_ERRORS as e:
        fail(str(e))
    for item in deleted:
        typer.echo(f"deleted {item}")


JobArgument = Annotated[str, typer.Argument(help="Job name, e.g. from 'easy_sm jobs ls -q'")]


def session_or_exit(cfg: Config) -> Any:
    try:
        return cloud.session(cfg)
    except AWS_ERRORS as e:
        fail(str(e))


@jobs.command("ls")
def list_jobs(
    ctx: typer.Context,
    limit: Annotated[int, typer.Option("-n", help="How many jobs to show")] = 10,
    quiet: Annotated[bool, typer.Option("--quiet", "-q", help="Print job names only")] = False,
    fmt: FormatOption = Format.table,
) -> None:
    """This app's training and processing jobs, newest first: name, kind, status, created, duration."""
    as_json = use_format(fmt)
    cfg = load_config(ctx)
    try:
        rows = cloud.list_jobs(session_or_exit(cfg), cfg.get("app_name"), limit)
    except AWS_ERRORS as e:
        fail(str(e))
    if as_json:
        emit_json(rows)
        return
    for row in rows:
        if quiet:
            typer.echo(row["name"])
        else:
            typer.echo(f"{row['name']:<42} {row['kind']:<6} {row['status']:<11} "
                       f"{row['created']:%Y-%m-%d %H:%M}  {row['duration']}")  # fmt: skip


@jobs.command()
def inspect(ctx: typer.Context, name: JobArgument, fmt: FormatOption = Format.table) -> None:
    """Show a job's status, instance, image, data locations, duration and failure reason."""
    as_json = use_format(fmt)
    s = session_or_exit(load_config(ctx))
    try:
        kind, job = cloud.find_job(s, name)
        tags = cloud.job_tags(s, job["TrainingJobArn"]) if kind == "training" else {}
    except AWS_ERRORS as e:
        fail(str(e))
    lines = cloud.inspect_lines(kind, job, cloud.now(), tags)
    if as_json:
        emit_json(dict(lines))
        return
    for label, value in lines:
        typer.echo(f"{label:<10} {value}")


@jobs.command()
def logs(
    ctx: typer.Context,
    name: JobArgument,
    follow: Annotated[bool, typer.Option("--follow", "-f", help="Keep printing new lines until the job ends")] = False,
) -> None:
    """Print a job's log lines (stdout), as \\[host] message."""
    s = session_or_exit(load_config(ctx))
    try:
        kind, _ = cloud.find_job(s, name)
        if follow:
            cloud.follow(s, kind, name, show_logs=True, log_out=sys.stdout)
        else:
            for line in cloud.new_log_lines(s, kind, name, {}):
                typer.echo(line)
    except KeyboardInterrupt:
        raise typer.Exit(130)
    except AWS_ERRORS as e:
        fail(str(e))


@jobs.command()
def cancel(ctx: typer.Context, name: JobArgument) -> None:
    """Stop a running job. Prints the job name."""
    s = session_or_exit(load_config(ctx))
    try:
        kind, job = cloud.find_job(s, name)
        status = job["TrainingJobStatus" if kind == "training" else "ProcessingJobStatus"]
        if status != "InProgress":
            fail(f"{name} is {status}; only InProgress jobs can be stopped")
        cloud.stop_job(s, kind, name)
    except AWS_ERRORS as e:
        fail(str(e))
    typer.echo(name)


@jobs.command()
def artifacts(ctx: typer.Context, name: JobArgument) -> None:
    """Print the S3 path of a training job's model.tar.gz."""
    try:
        kind, job = cloud.find_job(session_or_exit(load_config(ctx)), name)
    except AWS_ERRORS as e:
        fail(str(e))
    # SageMaker records a model path even for failed jobs, so the status decides, as for deploy.
    if kind != "training" or job["TrainingJobStatus"] != "Completed":
        fail(f"{name} has no usable model: only completed training jobs do")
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
    cfg = load_config(ctx)
    folder = local_dir if local_dir.is_absolute() else cfg.path.parent / local_dir
    if not folder.is_dir():
        fail(f"{folder} not found")
    try:
        target = s3_path or cfg.get("train.input") or s3_default(cfg, "data")
        plan = cloud.upload_plan(folder, target)
        if not plan:
            fail(f"{folder} has no files to upload")
        cloud.upload(session_or_exit(cfg), plan)
    except AWS_ERRORS as e:
        fail(str(e))
    typer.echo(target)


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
    cfg = load_config(ctx)
    try:
        text = image.dockerfile(image.python_version(cfg.path.parent))
    except ImageError as e:
        fail(str(e))
    typer.echo(DOCKERFILE_HEADER + text, nl=False)


SKILL_PATH = Path(".claude/skills/easy_sm/SKILL.md")


@app.command()
def skill(
    path: Annotated[Path, typer.Argument(help="Where to write it (default: .claude/skills/easy_sm/SKILL.md)")] = SKILL_PATH,
) -> None:
    """Write a SKILL.md that teaches coding agents (e.g. Claude Code) how to use easy_sm. Never overwrites."""
    if path.exists():
        fail(f"Not overwriting {path}; delete it first to get this version's guide")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text((files("easy_sm") / "skill.md").read_text())
    typer.echo(path)


def cli() -> None:
    app()


if __name__ == "__main__":
    cli()
