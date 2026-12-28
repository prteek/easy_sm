"""The `endpoints` commands."""

from typing import Annotated

import typer

from easy_sm.aws import Aws
from easy_sm.commands.options import (
    DryRunFlag,
    FormatOption,
    InstanceOption,
    LocalFlag,
    ModelOption,
    PortOption,
)
from easy_sm.config import Config
from easy_sm.containers import ServeContainer
from easy_sm.deployment import DeploymentPlanner, ModelSource, VariantsDeployment
from easy_sm.endpoints import Endpoint, LocalEndpoint, PredictionTarget
from easy_sm.errors import EasySmError, UsageError
from easy_sm.handler import Run
from easy_sm.output import Format, JsonOutput
from easy_sm.publishing import EcrPublisher, ImagePublisher

endpoints = typer.Typer(help="Serve, call and manage endpoints.", no_args_is_help=True)


def endpoint_of(cfg: Config, name: str | None, aws: Aws) -> Endpoint:
    """NAME argument → [endpoint] name → app_name."""
    return Endpoint(aws, name or cfg.get("endpoint.name") or cfg.get("app_name"))


@endpoints.command()
def serve(
    ctx: typer.Context, is_local: LocalFlag = False, port: PortOption = 8080, model: ModelOption = None
) -> None:
    """Serve the model trained with 'train --local' on 127.0.0.1. Ctrl-C stops it."""
    cli: Run = ctx.obj
    if not is_local:
        raise UsageError("serve only runs locally: use 'easy_sm endpoints serve --local'")
    project, docker = cli.open_project(), cli.docker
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
        cli.run_container(container)
    except KeyboardInterrupt:
        pass  # Ctrl-C also reaches docker, which stops the container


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
    cli: Run = ctx.obj
    source = ModelSource.from_options(latest, model, job, tarball, variants)
    project = cli.open_project()
    cfg = project.config
    project.for_model(model)  # only checks the name
    if variants:
        VariantsDeployment.check_config(cfg)
    aws = cli.connect(cfg)
    endpoint = endpoint_of(cfg, name, aws)
    publisher = ImagePublisher.choose(dry_run, project, cli.docker)
    planner = DeploymentPlanner(aws, project, publisher, endpoint.name, cfg.required_role())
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
    cli: Run = ctx.obj
    if not weight_pairs:
        raise UsageError("Give at least one --weight NAME=NUMBER, e.g. --weight control=50 --weight treatment=50")
    weights = Endpoint.parse_weights(weight_pairs)
    cfg = cli.open_project().config
    endpoint = endpoint_of(cfg, name, cli.connect(cfg))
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

    Each run goes back one more deploy, and there is no undo.
    Not after a failed deploy: SageMaker has already put the endpoint back.

    Prints the endpoint name once it is in service on that config.
    """
    cli: Run = ctx.obj
    cfg = cli.open_project().config
    endpoint = endpoint_of(cfg, name, cli.connect(cfg))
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
    cli: Run = ctx.obj
    body = PredictionTarget.read_body(data)
    target: PredictionTarget
    if is_local:
        target = LocalEndpoint(port)
    else:
        cfg = cli.open_project().config
        target = endpoint_of(cfg, name, cli.connect(cfg))
    typer.echo(target.invoke(body, content_type, variant).decode())


@endpoints.command("ls")
def list_endpoints(ctx: typer.Context, fmt: FormatOption = Format.table) -> None:
    """List endpoints in this account and region, newest first: name, status, created."""
    cli: Run = ctx.obj
    output = cli.use_format(fmt)
    cfg = cli.open_project().config
    rows = Endpoint.summaries(cli.connect(cfg))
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
    cli: Run = ctx.obj
    output = cli.use_format(fmt)
    cfg = cli.open_project().config
    lines = endpoint_of(cfg, name, cli.connect(cfg)).details().lines()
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
    cli: Run = ctx.obj
    cfg = cli.open_project().config
    # Not endpoint_of(): an empty name must be an error here, not the default endpoint.
    deleted = Endpoint(cli.connect(cfg), name).delete(delete_config)
    for item in deleted:
        typer.echo(f"deleted {item}")
