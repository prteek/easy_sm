"""Endpoints that answer predictions: in SageMaker, or served on this machine."""

import re
import sys
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from botocore.exceptions import ClientError

from easy_sm.aws import Aws
from easy_sm.deployment import Deployment
from easy_sm.errors import (
    CloudError,
    EasySmError,
    InvalidValue,
    StillRunning,
    UsageError,
)


class PredictionTarget(ABC):
    """Anything a prediction request can be sent to."""

    @abstractmethod
    def invoke(self, body: bytes, content_type: str, variant: str | None = None) -> bytes:
        """Send one request and return the answer."""

    @staticmethod
    def read_body(data: str) -> bytes:
        """'-d {...}' is sent as is; '-d @file.json' sends the file's contents."""
        if data.startswith("@"):
            try:
                return Path(data[1:]).read_bytes()
            except OSError as e:
                raise InvalidValue(str(e)) from e
        return data.encode()


class LocalEndpoint(PredictionTarget):
    """The container that `endpoints serve --local` runs. It serves one model, so it has no variants."""

    def __init__(self, port: int) -> None:
        self._port = port

    def invoke(self, body: bytes, content_type: str, variant: str | None = None) -> bytes:
        if variant:
            raise UsageError("--variant applies to SageMaker endpoints only: a local endpoint serves one model")
        request = urllib.request.Request(
            f"http://127.0.0.1:{self._port}/invocations", data=body, headers={"Content-Type": content_type}
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                status, answer = response.status, response.read()
        except urllib.error.HTTPError as e:
            status, answer = e.code, e.read()
        except urllib.error.URLError as e:
            raise EasySmError(
                f"Nothing answering on port {self._port}. Start it with 'easy_sm endpoints serve --local'."
            ) from e
        if status != 200:
            raise EasySmError(f"HTTP {status}: {answer.decode()}")
        return answer


@dataclass(frozen=True)
class EndpointDetails:
    """What `endpoints describe` shows, from SageMaker's descriptions."""

    endpoint: Mapping[str, Any]
    variants: Sequence[Mapping[str, Any]]  # each {"variant": from the config, "model": its description}

    def lines(self) -> list[tuple[str, str]]:
        """Label/value pairs. One variant: size, model data, image, env. Several: each variant's
        share of traffic, then those lines per variant."""
        desc = self.endpoint
        lines = [("name", desc["EndpointName"]), ("status", desc["EndpointStatus"]),
                 ("config", desc["EndpointConfigName"])]  # fmt: skip
        if len(self.variants) == 1:
            lines += self._variant_lines("", self.variants[0])
        else:
            lines.append(("variants", self._traffic()))
            for v in self.variants:
                lines += self._variant_lines(f"{v['variant']['VariantName']} ", v)
        lines.append(("updated", f"{desc['LastModifiedTime']:%Y-%m-%d %H:%M:%S}"))
        if desc.get("FailureReason"):
            lines.append(("failure", desc["FailureReason"]))
        return lines

    def _traffic(self) -> str:
        """'control 75%, treatment 25%'."""
        weights = {v["VariantName"]: v.get("CurrentWeight", 0.0) for v in self.endpoint.get("ProductionVariants", [])}
        total = sum(weights.values()) or 1.0
        names = [v["variant"]["VariantName"] for v in self.variants]
        return ", ".join(f"{name} {weights.get(name, 0.0) / total:.0%}" for name in names)

    @staticmethod
    def _variant_lines(prefix: str, details: Mapping[str, Any]) -> list[tuple[str, str]]:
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


class Endpoint(PredictionTarget):
    """A SageMaker endpoint, which may not exist yet. Models and configs it no longer uses are never
    deleted: SageMaker may need them to roll back a failed update, and so may rollback()."""

    NAME_PATTERN: ClassVar[re.Pattern[str]] = re.compile(r"[a-zA-Z0-9](-*[a-zA-Z0-9]){0,62}")  # SageMaker's rule
    SETTLED: ClassVar[set[str]] = {"InService", "Failed", "OutOfService", "UpdateRollbackFailed"}
    PREVIOUS_CONFIG_TAG: ClassVar[str] = "easy_sm:previous-config"

    def __init__(self, aws: Aws, name: str) -> None:
        if not self.NAME_PATTERN.fullmatch(name):
            raise CloudError(f"Invalid endpoint name '{name}': letters, digits and hyphens, at most 63 characters")
        self.name = name
        self._aws = aws

    @property
    def _sagemaker(self) -> Any:
        return self._aws.client("sagemaker")

    # --- looking ---

    @staticmethod
    def summaries(aws: Aws) -> list[dict[str, Any]]:
        """Every endpoint in the account and region, newest first."""
        query = {"SortBy": "CreationTime", "SortOrder": "Descending", "MaxResults": 100}
        return aws.client("sagemaker").list_endpoints(**query)["Endpoints"]

    def find(self) -> dict[str, Any] | None:
        """SageMaker's description, or None if there is no such endpoint."""
        try:
            return self._describe()
        except ClientError as e:
            if "Could not find endpoint" in str(e):
                return None
            raise

    def details(self) -> EndpointDetails:
        sm, desc = self._sagemaker, self._describe()
        config = sm.describe_endpoint_config(EndpointConfigName=desc["EndpointConfigName"])
        variants = [{"variant": v, "model": sm.describe_model(ModelName=v["ModelName"])}
                    for v in config["ProductionVariants"]]  # fmt: skip
        return EndpointDetails(desc, variants)

    def _describe(self) -> dict[str, Any]:
        return self._sagemaker.describe_endpoint(EndpointName=self.name)

    # --- predictions ---

    def invoke(self, body: bytes, content_type: str, variant: str | None = None) -> bytes:
        request = self.invoke_request(body, content_type, variant)
        return self._aws.client("sagemaker-runtime").invoke_endpoint(**request)["Body"].read()

    def invoke_request(self, body: bytes, content_type: str, variant: str | None = None) -> dict[str, Any]:
        request: dict[str, Any] = {"EndpointName": self.name, "ContentType": content_type, "Body": body}
        if variant:
            request["TargetVariant"] = variant
        return request

    # --- deploying ---

    def deploy(self, deployment: Deployment) -> None:
        """Create the models and config, then create the endpoint or point it at the new config. The
        config is tagged with the one it replaces, for rollback."""
        sm, existing = self._sagemaker, self.find()
        previous = existing["EndpointConfigName"] if existing else None
        if previous:
            try:
                sm.describe_endpoint_config(EndpointConfigName=previous)
            except ClientError as e:
                raise CloudError(
                    f"{self.name} uses config {previous}, which no longer exists, so "
                    f"SageMaker can't update it. Delete the endpoint and deploy again."
                ) from e
        for model in deployment.model_requests():
            sm.create_model(**model)
        sm.create_endpoint_config(**self.with_previous_config(deployment.config_request(), previous))
        change = sm.update_endpoint if existing else sm.create_endpoint
        change(EndpointName=self.name, EndpointConfigName=deployment.config_name)

    @classmethod
    def with_previous_config(cls, config: dict[str, Any], previous: str | None) -> dict[str, Any]:
        """Tag a new endpoint config with the config the endpoint was on, so rollback knows where to go."""
        if previous is None:
            return config
        return {**config, "Tags": [{"Key": cls.PREVIOUS_CONFIG_TAG, "Value": previous}]}

    def wait_until_serving(self, config: str | None = None, doing: str = "updating") -> None:
        """Wait until the endpoint stops changing, then fail unless it serves this config (any, if None)."""
        desc = self._wait(doing)
        problem = self.problem_with(desc, config or desc["EndpointConfigName"])
        if problem:
            raise EasySmError(f"{self.name} {problem}")

    def _wait(self, doing: str, poll: float = 15.0) -> dict[str, Any]:
        """Print status changes to stderr until it settles. Ctrl-C stops only the waiting; the message
        says what the endpoint keeps doing."""
        last = ""
        try:
            while True:
                desc = self._describe()
                if desc["EndpointStatus"] != last:
                    last = desc["EndpointStatus"]
                    print(f"[status] {last}", file=sys.stderr)
                if last in self.SETTLED:
                    return desc
                time.sleep(poll)
        except KeyboardInterrupt:
            raise StillRunning(
                f"Stopped waiting; {self.name} keeps {doing}. Check it with: easy_sm endpoints describe {self.name}"
            ) from None

    @staticmethod
    def problem_with(description: Mapping[str, Any], config: str) -> str | None:
        """None if the endpoint is serving this config, else what went wrong. A failed update
        rolls back and ends InService on the OLD config, so InService alone proves nothing."""
        status, serving = description["EndpointStatus"], description["EndpointConfigName"]
        if status != "InService":
            return f"{status}: {description.get('FailureReason', 'no reason given')}"
        if serving == config:
            return None
        return f"update rolled back: still serving {serving}. {description.get('FailureReason', '')}".strip()

    # --- changing what it serves ---

    def set_traffic(self, weights: Mapping[str, float]) -> None:
        current = {v["VariantName"]: v["CurrentWeight"] for v in self._describe()["ProductionVariants"]}
        self._sagemaker.update_endpoint_weights_and_capacities(**self.traffic_request(current, weights))

    def traffic_request(self, current: Mapping[str, float], weights: Mapping[str, float]) -> dict[str, Any]:
        """New weights for the named variants only."""
        for name, weight in weights.items():
            if name not in current:
                raise InvalidValue(f"No variant '{name}' on {self.name}. Its variants: {', '.join(sorted(current))}")
            if weight < 0:
                raise InvalidValue(f"Weight of '{name}' must not be below 0")
        if sum({**current, **weights}.values()) <= 0:
            raise InvalidValue("That would send no traffic at all: all variants would have weight 0")
        return {
            "EndpointName": self.name,
            "DesiredWeightsAndCapacities": [
                {"VariantName": name, "DesiredWeight": float(weight)} for name, weight in weights.items()
            ],
        }

    @staticmethod
    def parse_weights(pairs: Iterable[str]) -> dict[str, float]:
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

    def rollback(self) -> str:
        """Point it back at the config recorded on its current one; return that config."""
        sm, current = self._sagemaker, self._describe()["EndpointConfigName"]
        arn = sm.describe_endpoint_config(EndpointConfigName=current)["EndpointConfigArn"]
        target = self.rollback_target({t["Key"]: t["Value"] for t in sm.list_tags(ResourceArn=arn)["Tags"]})
        try:
            sm.describe_endpoint_config(EndpointConfigName=target)
        except ClientError as e:
            raise CloudError(f"{self.name}: the earlier config {target} no longer exists") from e
        sm.update_endpoint(EndpointName=self.name, EndpointConfigName=target)
        return target

    def rollback_target(self, config_tags: Mapping[str, str]) -> str:
        """The config to go back to: the one recorded when the current config was deployed."""
        if self.PREVIOUS_CONFIG_TAG not in config_tags:
            raise CloudError(
                f"{self.name}: no earlier config recorded on its current config (it was the endpoint's first "
                "deploy, or deployed before easy_sm 3.1). Deploy the model you want instead."
            )
        return config_tags[self.PREVIOUS_CONFIG_TAG]

    def delete(self, delete_config: bool) -> list[str]:
        """Delete the endpoint (and, if asked, its current config). Return what was deleted."""
        sm, config = self._sagemaker, self._describe()["EndpointConfigName"]
        sm.delete_endpoint(EndpointName=self.name)
        deleted = [f"endpoint {self.name}"]
        if delete_config:
            sm.delete_endpoint_config(EndpointConfigName=config)
            deleted.append(f"endpoint config {config}")
        return deleted
