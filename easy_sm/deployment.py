"""What to put on an endpoint: where each model comes from, what it runs on, and the requests that say so."""

import sys
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, ClassVar

from easy_sm.aws import Aws, ResourceName, S3Path
from easy_sm.config import Config, VariantSpec
from easy_sm.errors import (
    CloudError,
    ConfigError,
    EasySmError,
    InvalidValue,
    UsageError,
)
from easy_sm.jobs import JobRepository, TrainingJob
from easy_sm.project import Project
from easy_sm.publishing import ImagePublisher

# --- where a model comes from ---


@dataclass(frozen=True)
class ResolvedModel:
    """A model in S3 and the image that serves it."""

    data: str
    image_uri: str
    source: dict[str, Any]  # for --dry-run: how it was chosen

    @property
    def image_hash(self) -> str:
        """'…/churn:a1b2c3d4e5f6' → 'a1b2c3d4e5f6'."""
        return self.image_uri.rsplit(":", 1)[1]


class ModelSource(ABC):
    """One way to choose a model. Creating one asks nothing of AWS; resolve() does."""

    @abstractmethod
    def resolve(self, aws: Aws, app: str, publisher: ImagePublisher) -> ResolvedModel: ...

    @staticmethod
    def from_options(
        latest: bool, model: str | None, job: str | None, tarball: str | None, variants: bool
    ) -> "ModelSource | None":
        """The source for the deploy options. None for --variants: each variant has its own."""
        if sum([latest, model is not None, job is not None, tarball is not None, variants]) != 1:
            raise UsageError("Choose exactly one of --latest, --model NAME, --job JOB, --tarball S3 or --variants")
        if model is not None:
            if model.startswith("s3://"):
                raise EasySmError(
                    f"--model takes a model name from easy_sm.toml since 3.0; for an S3 file use: --tarball {model}"
                )
            return LatestModelJob(model)
        if job is not None:
            return NamedJob(job)
        if tarball is not None:
            return Tarball(tarball)
        return LatestJob() if latest else None

    @staticmethod
    def of_variant(spec: VariantSpec) -> "ModelSource":
        if spec.job is not None:
            return NamedJob(spec.job)
        if spec.model is not None:
            return LatestModelJob(spec.model)
        raise ConfigError(f"Variant {spec.name} needs a model or a job")


class JobSource(ModelSource):
    """A completed training job: its model and the exact code it was trained with."""

    @abstractmethod
    def _job_name(self, jobs: JobRepository) -> str: ...

    def resolve(self, aws: Aws, app: str, publisher: ImagePublisher) -> ResolvedModel:
        job = TrainingJob(aws, self._job_name(JobRepository(aws, app)))
        job.refresh()
        if job.status != "Completed":
            raise CloudError(f"{job.name} is {job.status}, not Completed")
        return ResolvedModel(job.model_data, job.image_uri, {"job": job.name})


@dataclass(frozen=True)
class LatestJob(JobSource):
    def _job_name(self, jobs: JobRepository) -> str:
        return jobs.latest_trained()


@dataclass(frozen=True)
class LatestModelJob(JobSource):
    model: str

    def _job_name(self, jobs: JobRepository) -> str:
        return jobs.latest_trained(self.model)


@dataclass(frozen=True)
class NamedJob(JobSource):
    job: str

    def _job_name(self, jobs: JobRepository) -> str:
        return self.job


@dataclass(frozen=True)
class Tarball(ModelSource):
    """A model.tar.gz in S3, served by the project's current code."""

    uri: str

    def resolve(self, aws: Aws, app: str, publisher: ImagePublisher) -> ResolvedModel:
        S3Path(self.uri).require_data(aws, "Check the path; easy_sm jobs artifacts JOB prints a job's model")
        image = publisher.publish(aws)
        plan = {"image": image.plan} if image.plan else {}
        return ResolvedModel(self.uri, image.uri, {"tarball": self.uri, **plan})


# --- what it runs on ---


class Hosting(ABC):
    @abstractmethod
    def settings(self) -> dict[str, Any]:
        """Its part of a production variant."""

    @staticmethod
    def from_config(cfg: Config, instance: str | None) -> "Hosting":
        """What [endpoint] asks for; instance is the --instance flag."""
        if cfg.get("endpoint.serverless"):
            return ServerlessHosting(cfg.get("endpoint.memory"), cfg.get("endpoint.concurrency"))
        return InstanceHosting(cfg.get("endpoint.instance", instance))


@dataclass(frozen=True)
class InstanceHosting(Hosting):
    instance: str
    count: int = 1

    def settings(self) -> dict[str, Any]:
        return {"InstanceType": self.instance, "InitialInstanceCount": self.count}


@dataclass(frozen=True)
class ServerlessHosting(Hosting):
    memory: int
    concurrency: int

    MEMORY_SIZES: ClassVar[tuple[int, ...]] = (1024, 2048, 3072, 4096, 5120, 6144)

    def __post_init__(self) -> None:
        if self.memory not in self.MEMORY_SIZES:
            raise InvalidValue(f"endpoint.memory must be one of {', '.join(map(str, self.MEMORY_SIZES))}")
        if not 1 <= self.concurrency <= 200:
            raise InvalidValue("endpoint.concurrency must be between 1 and 200")

    def settings(self) -> dict[str, Any]:
        return {"ServerlessConfig": {"MemorySizeInMB": self.memory, "MaxConcurrency": self.concurrency}}


# --- the whole deployment ---


@dataclass(frozen=True, kw_only=True)
class Deployment(ABC):
    """Everything one deploy sends. All its names carry the same time, so a redeploy never collides
    with the config the endpoint is still using."""

    endpoint: str
    role: str
    env: Mapping[str, str] = field(default_factory=dict)
    when: datetime = field(default_factory=lambda: datetime.now(UTC))

    @property
    @abstractmethod
    def config_name(self) -> str: ...

    @abstractmethod
    def model_requests(self) -> list[dict[str, Any]]: ...

    @abstractmethod
    def _production_variants(self) -> list[dict[str, Any]]: ...

    @abstractmethod
    def plan(self) -> dict[str, Any]:
        """For --dry-run: the sources and requests."""

    def config_request(self) -> dict[str, Any]:
        return {"EndpointConfigName": self.config_name, "ProductionVariants": self._production_variants()}

    def _model_request(self, name: str, model: ResolvedModel) -> dict[str, Any]:
        # SageMaker unpacks model.tar.gz into /opt/ml/model, where Handler(model_dir) reads it
        container: dict[str, Any] = {"Image": model.image_uri, "ModelDataUrl": model.data}
        if self.env:
            container["Environment"] = dict(self.env)
        return {"ModelName": name, "ExecutionRoleArn": self.role, "PrimaryContainer": container}


@dataclass(frozen=True, kw_only=True)
class SingleModelDeployment(Deployment):
    model: ResolvedModel
    hosting: Hosting

    @property
    def config_name(self) -> str:
        return str(ResourceName(self.endpoint, self.model.image_hash, self.when))

    def model_requests(self) -> list[dict[str, Any]]:
        return [self._model_request(self.config_name, self.model)]  # model and config share one name

    def _production_variants(self) -> list[dict[str, Any]]:
        return [{"VariantName": "AllTraffic", "ModelName": self.config_name, **self.hosting.settings()}]

    def plan(self) -> dict[str, Any]:
        return {"source": self.model.source, "model": self.model_requests()[0],
                "endpoint_config": self.config_request()}  # fmt: skip


@dataclass(frozen=True)
class Variant:
    name: str
    model: ResolvedModel
    hosting: InstanceHosting  # serverless endpoints take one model only
    weight: float


@dataclass(frozen=True, kw_only=True)
class VariantsDeployment(Deployment):
    """Several models sharing the traffic. Weights are relative: 80 and 20 send 80% and 20% of requests."""

    variants: Sequence[Variant]

    MAX_VARIANTS: ClassVar[int] = 10  # SageMaker's limit per endpoint config

    def __post_init__(self) -> None:
        if not 1 <= len(self.variants) <= self.MAX_VARIANTS:
            raise InvalidValue(f"An endpoint takes 1 to {self.MAX_VARIANTS} variants, got {len(self.variants)}")
        if sum(v.weight for v in self.variants) <= 0:
            raise InvalidValue("The variants' weights add up to 0: at least one weight must be above 0")

    @staticmethod
    def check_config(cfg: Config) -> None:
        """Say what is missing for --variants before asking AWS anything."""
        if not cfg.variants:
            raise EasySmError(f"No variants in {cfg.path.name}. Add one table per variant, e.g.\n"
                              '[endpoint.variants.control]\nmodel = "baseline"\nweight = 80')  # fmt: skip
        if cfg.get("endpoint.serverless"):
            raise EasySmError(
                "--variants needs instances: set endpoint.serverless = false (serverless endpoints take one model)"
            )

    @property
    def config_name(self) -> str:
        return str(ResourceName(self.endpoint, self.variants[0].model.image_hash, self.when))

    def _model_name(self, variant: Variant) -> str:
        return str(ResourceName.for_variant(self.endpoint, variant.name, variant.model.image_hash, self.when))

    def model_requests(self) -> list[dict[str, Any]]:
        return [self._model_request(self._model_name(v), v.model) for v in self.variants]

    def _production_variants(self) -> list[dict[str, Any]]:
        return [
            {"VariantName": v.name, "ModelName": self._model_name(v), **v.hosting.settings(),
             "InitialVariantWeight": float(v.weight)}
            for v in self.variants
        ]  # fmt: skip

    def plan(self) -> dict[str, Any]:
        return {"source": {v.name: {**v.model.source, "weight": v.weight} for v in self.variants},
                "models": self.model_requests(), "endpoint_config": self.config_request()}  # fmt: skip


class DeploymentPlanner:
    """Turns the project's settings and a chosen source into a Deployment. With a DryRunPublisher it
    changes nothing."""

    def __init__(self, aws: Aws, project: Project, publisher: ImagePublisher, endpoint: str, role: str) -> None:
        self._aws = aws
        self._config = project.config
        self._publisher = publisher
        self._endpoint = endpoint
        self._role = role

    def single(self, source: ModelSource, instance: str | None) -> SingleModelDeployment:
        model = self._resolve(source)
        if "job" in model.source:
            print(f"Deploying {model.source['job']}", file=sys.stderr)
        return SingleModelDeployment(
            endpoint=self._endpoint, role=self._role, env=self._env, model=model,
            hosting=Hosting.from_config(self._config, instance),
        )  # fmt: skip

    def variants(self, instance: str | None) -> VariantsDeployment:
        """One model per [endpoint.variants.NAME] table."""
        variants = []
        for name, spec in self._config.variants.items():
            model = self._resolve(ModelSource.of_variant(spec))
            print(f"Variant {name}: {model.source['job']}", file=sys.stderr)
            hosting = InstanceHosting(spec.instance or self._config.get("endpoint.instance", instance), spec.count)
            variants.append(Variant(name, model, hosting, spec.weight))
        return VariantsDeployment(endpoint=self._endpoint, role=self._role, env=self._env, variants=variants)

    @property
    def _env(self) -> dict[str, str]:
        return self._config.get("endpoint.env") or {}

    def _resolve(self, source: ModelSource) -> ResolvedModel:
        return source.resolve(self._aws, self._config.get("app_name"), self._publisher)
