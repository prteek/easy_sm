"""SageMaker endpoints: requests (pure and tested) and the thin calls that send them."""

import re
import sys
import time
from datetime import UTC, datetime
from typing import Any

from botocore.exceptions import ClientError

from easy_sm.aws import Aws
from easy_sm.errors import CloudError, InvalidValue, StillRunning, UsageError


def now() -> datetime:
    return datetime.now(UTC)


# --- endpoints: names and requests (pure) ---

NAME_PATTERN = re.compile(r"[a-zA-Z0-9](-*[a-zA-Z0-9]){0,62}")  # SageMaker endpoint, model and config names
SERVERLESS_MEMORY = (1024, 2048, 3072, 4096, 5120, 6144)
ENDPOINT_DONE = {"InService", "Failed", "OutOfService", "UpdateRollbackFailed"}


def check_endpoint_name(name: str) -> None:
    if not NAME_PATTERN.fullmatch(name):
        raise CloudError(f"Invalid endpoint name '{name}': letters, digits and hyphens, at most 63 characters")


def model_request(
    name: str, image: str, model_s3: str, role: str, env: dict[str, str] | None = None
) -> dict[str, Any]:
    # SageMaker unpacks model.tar.gz into /opt/ml/model, where Handler(model_dir) reads it
    container: dict[str, Any] = {"Image": image, "ModelDataUrl": model_s3}
    if env:
        container["Environment"] = env
    return {"ModelName": name, "ExecutionRoleArn": role, "PrimaryContainer": container}


def endpoint_config_request(
    name: str, model: str, instance: str, serverless: bool, memory: int, concurrency: int
) -> dict[str, Any]:
    variant: dict[str, Any] = {"VariantName": "AllTraffic", "ModelName": model}
    if serverless:
        if memory not in SERVERLESS_MEMORY:
            raise InvalidValue(f"endpoint.memory must be one of {', '.join(map(str, SERVERLESS_MEMORY))}")
        if not 1 <= concurrency <= 200:
            raise InvalidValue("endpoint.concurrency must be between 1 and 200")
        variant["ServerlessConfig"] = {"MemorySizeInMB": memory, "MaxConcurrency": concurrency}
    else:
        variant.update({"InstanceType": instance, "InitialInstanceCount": 1})
    return {"EndpointConfigName": name, "ProductionVariants": [variant]}


MAX_VARIANTS = 10  # SageMaker's limit of production variants per endpoint config
PREVIOUS_CONFIG_TAG = "easy_sm:previous-config"


def variants_config_request(name: str, variants: list[dict[str, Any]]) -> dict[str, Any]:
    """Endpoint config with one production variant per {name, model, instance, count, weight}.
    Weights are relative: 80 and 20 send 80% and 20% of requests."""
    if not 1 <= len(variants) <= MAX_VARIANTS:
        raise InvalidValue(f"An endpoint takes 1 to {MAX_VARIANTS} variants, got {len(variants)}")
    if sum(v["weight"] for v in variants) <= 0:
        raise InvalidValue("The variants' weights add up to 0: at least one weight must be above 0")
    return {
        "EndpointConfigName": name,
        "ProductionVariants": [
            {"VariantName": v["name"], "ModelName": v["model"], "InstanceType": v["instance"],
             "InitialInstanceCount": v["count"], "InitialVariantWeight": float(v["weight"])}
            for v in variants
        ],
    }  # fmt: skip


def with_previous_config(config: dict[str, Any], previous: str | None) -> dict[str, Any]:
    """Tag a new endpoint config with the config the endpoint was on, so rollback knows where to go."""
    if previous is None:
        return config
    return {**config, "Tags": [{"Key": PREVIOUS_CONFIG_TAG, "Value": previous}]}


def rollback_target(endpoint: str, tags: dict[str, str]) -> str:
    """The config to go back to: the one recorded when the current config was deployed."""
    if PREVIOUS_CONFIG_TAG not in tags:
        raise CloudError(
            f"{endpoint}: no earlier config recorded on its current config (it was the endpoint's first "
            "deploy, or deployed before easy_sm 3.1). Deploy the model you want instead."
        )
    return tags[PREVIOUS_CONFIG_TAG]


def parse_weights(pairs: list[str]) -> dict[str, float]:
    """['control=50', 'treatment=12.5'] → {'control': 50.0, 'treatment': 12.5}."""
    weights: dict[str, float] = {}
    for pair in pairs:
        name, _, number = pair.partition("=")
        try:
            weights[name] = float(number)
        except ValueError:
            name = ""
        if not name:
            raise UsageError(f"--weight '{pair}' must look like NAME=NUMBER, e.g. control=80")
    return weights


def traffic_request(endpoint: str, current: dict[str, float], weights: dict[str, float]) -> dict[str, Any]:
    """UpdateEndpointWeightsAndCapacities request: new weights for the named variants only."""
    for name, weight in weights.items():
        if name not in current:
            raise InvalidValue(f"No variant '{name}' on {endpoint}. Its variants: {', '.join(sorted(current))}")
        if weight < 0:
            raise InvalidValue(f"Weight of '{name}' must not be below 0")
    if sum({**current, **weights}.values()) <= 0:
        raise InvalidValue("That would send no traffic at all: all variants would have weight 0")
    return {
        "EndpointName": endpoint,
        "DesiredWeightsAndCapacities": [{"VariantName": n, "DesiredWeight": float(w)} for n, w in weights.items()],
    }


def invoke_request(endpoint: str, body: bytes, content_type: str, variant: str | None = None) -> dict[str, Any]:
    request: dict[str, Any] = {"EndpointName": endpoint, "ContentType": content_type, "Body": body}
    if variant:
        request["TargetVariant"] = variant
    return request


def deploy_outcome(endpoint: dict[str, Any], new_config: str) -> str | None:
    """None if the endpoint is serving the new config, else what went wrong. A failed update
    rolls back and ends InService on the OLD config, so InService alone proves nothing."""
    status = endpoint["EndpointStatus"]
    if status == "InService" and endpoint["EndpointConfigName"] == new_config:
        return None
    if status == "InService":
        return (f"update rolled back: still serving {endpoint['EndpointConfigName']}. "
                f"{endpoint.get('FailureReason', '')}").strip()
    return f"{status}: {endpoint.get('FailureReason', 'no reason given')}"


def image_hash_of(image_uri: str) -> str:
    """'…/churn:a1b2c3d4e5f6' → 'a1b2c3d4e5f6'."""
    return image_uri.rsplit(":", 1)[1]


# --- endpoints: AWS calls ---


def job_source(aws: Aws, job: str) -> tuple[str, str]:
    """(model.tar.gz S3 path, image URI) of a completed training job: the model and the exact
    code it was trained with."""
    desc = aws.client("sagemaker").describe_training_job(TrainingJobName=job)
    if desc["TrainingJobStatus"] != "Completed":
        raise CloudError(f"{job} is {desc['TrainingJobStatus']}, not Completed")
    return desc["ModelArtifacts"]["S3ModelArtifacts"], desc["AlgorithmSpecification"]["TrainingImage"]


def find_endpoint(aws: Aws, name: str) -> dict[str, Any] | None:
    try:
        return aws.client("sagemaker").describe_endpoint(EndpointName=name)
    except ClientError as e:
        if "Could not find endpoint" in str(e):
            return None
        raise


def deploy(aws: Aws, endpoint: str, models: list[dict[str, Any]], config: dict[str, Any]) -> None:
    """Create the models and config, then create the endpoint or point it at the new config. The
    config is tagged with the one it replaces, for rollback. Old models and configs are never
    deleted: SageMaker may need them to roll back a failed update, and so may `endpoints rollback`."""
    sm = aws.client("sagemaker")
    existing = find_endpoint(aws, endpoint)
    if existing:
        try:
            sm.describe_endpoint_config(EndpointConfigName=existing["EndpointConfigName"])
        except ClientError as e:
            raise CloudError(
                f"{endpoint} uses config {existing['EndpointConfigName']}, which no longer exists, so "
                f"SageMaker can't update it. Delete the endpoint and deploy again."
            ) from e
    for model in models:
        sm.create_model(**model)
    sm.create_endpoint_config(**with_previous_config(config, existing["EndpointConfigName"] if existing else None))
    if existing:
        sm.update_endpoint(EndpointName=endpoint, EndpointConfigName=config["EndpointConfigName"])
    else:
        sm.create_endpoint(EndpointName=endpoint, EndpointConfigName=config["EndpointConfigName"])


def wait_for_endpoint(aws: Aws, endpoint: str, doing: str = "updating", poll: float = 15.0) -> dict[str, Any]:
    """Wait until the endpoint stops changing, printing status changes to stderr. Ctrl-C stops
    only the waiting; the message says what the endpoint keeps doing."""
    sm = aws.client("sagemaker")
    last = ""
    try:
        while True:
            desc = sm.describe_endpoint(EndpointName=endpoint)
            if desc["EndpointStatus"] != last:
                last = desc["EndpointStatus"]
                print(f"[status] {last}", file=sys.stderr)
            if last in ENDPOINT_DONE:
                return desc
            time.sleep(poll)
    except KeyboardInterrupt:
        raise StillRunning(
            f"Stopped waiting; {endpoint} keeps {doing}. Check it with: easy_sm endpoints describe {endpoint}"
        ) from None


def invoke_endpoint(
    aws: Aws, endpoint: str, body: bytes, content_type: str, variant: str | None = None
) -> bytes:
    response = aws.client("sagemaker-runtime").invoke_endpoint(**invoke_request(endpoint, body, content_type, variant))
    return response["Body"].read()


def set_traffic(aws: Aws, endpoint: str, weights: dict[str, float]) -> None:
    sm = aws.client("sagemaker")
    desc = sm.describe_endpoint(EndpointName=endpoint)
    current = {v["VariantName"]: v["CurrentWeight"] for v in desc["ProductionVariants"]}
    sm.update_endpoint_weights_and_capacities(**traffic_request(endpoint, current, weights))


def rollback(aws: Aws, endpoint: str) -> str:
    """Point the endpoint back at the config recorded on its current one; return that config."""
    sm = aws.client("sagemaker")
    current = sm.describe_endpoint(EndpointName=endpoint)["EndpointConfigName"]
    arn = sm.describe_endpoint_config(EndpointConfigName=current)["EndpointConfigArn"]
    target = rollback_target(endpoint, {t["Key"]: t["Value"] for t in sm.list_tags(ResourceArn=arn)["Tags"]})
    try:
        sm.describe_endpoint_config(EndpointConfigName=target)
    except ClientError as e:
        raise CloudError(f"{endpoint}: the earlier config {target} no longer exists") from e
    sm.update_endpoint(EndpointName=endpoint, EndpointConfigName=target)
    return target


def list_endpoints(aws: Aws) -> list[dict[str, Any]]:
    return aws.client("sagemaker").list_endpoints(SortBy="CreationTime", SortOrder="Descending", MaxResults=100)[
        "Endpoints"
    ]


def endpoint_details(aws: Aws, endpoint: str) -> dict[str, Any]:
    """The endpoint and, for each variant of its current config, the variant and its model."""
    sm = aws.client("sagemaker")
    desc = sm.describe_endpoint(EndpointName=endpoint)
    config = sm.describe_endpoint_config(EndpointConfigName=desc["EndpointConfigName"])
    variants = [{"variant": v, "model": sm.describe_model(ModelName=v["ModelName"])}
                for v in config["ProductionVariants"]]  # fmt: skip
    return {"endpoint": desc, "variants": variants}


def describe_lines(details: dict[str, Any]) -> list[tuple[str, str]]:
    """Pure: the label/value pairs `endpoints describe` prints. One variant: size, model data,
    image, env. Several: each variant's share of traffic, then those lines per variant."""
    desc, variants = details["endpoint"], details["variants"]
    lines = [("name", desc["EndpointName"]), ("status", desc["EndpointStatus"]), ("config", desc["EndpointConfigName"])]
    if len(variants) == 1:
        lines += _variant_lines("", variants[0])
    else:
        weights = {v["VariantName"]: v.get("CurrentWeight", 0.0) for v in desc.get("ProductionVariants", [])}
        total = sum(weights.values()) or 1.0
        lines.append(("variants", ", ".join(
            f"{v['variant']['VariantName']} {weights.get(v['variant']['VariantName'], 0.0) / total:.0%}"
            for v in variants)))  # fmt: skip
        for v in variants:
            lines += _variant_lines(f"{v['variant']['VariantName']} ", v)
    lines.append(("updated", f"{desc['LastModifiedTime']:%Y-%m-%d %H:%M:%S}"))
    if desc.get("FailureReason"):
        lines.append(("failure", desc["FailureReason"]))
    return lines


def _variant_lines(prefix: str, details: dict[str, Any]) -> list[tuple[str, str]]:
    variant, container = details["variant"], details["model"]["PrimaryContainer"]
    serverless = variant.get("ServerlessConfig")
    size = (f"serverless, {serverless['MemorySizeInMB']} MB, max concurrency {serverless['MaxConcurrency']}"
            if serverless else f"{variant['InstanceType']} × {variant['InitialInstanceCount']}")
    return [
        (f"{prefix}size", size),
        (f"{prefix}model data", container.get("ModelDataUrl", "-")),
        (f"{prefix}image", container["Image"]),
        (f"{prefix}env", ", ".join(sorted(container.get("Environment", {}))) or "-"),
    ]


def delete_endpoint(aws: Aws, endpoint: str, delete_config: bool) -> list[str]:
    """Delete the endpoint (and, if asked, its current config). Return what was deleted."""
    sm = aws.client("sagemaker")
    config = sm.describe_endpoint(EndpointName=endpoint)["EndpointConfigName"]
    sm.delete_endpoint(EndpointName=endpoint)
    deleted = [f"endpoint {endpoint}"]
    if delete_config:
        sm.delete_endpoint_config(EndpointConfigName=config)
        deleted.append(f"endpoint config {config}")
    return deleted
