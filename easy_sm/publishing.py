"""Get the project's image where it has to be: built here, or pushed to ECR. With --dry-run, only say
what would happen."""

import base64
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from easy_sm.aws import Aws
from easy_sm.docker import Docker
from easy_sm.errors import ImageError
from easy_sm.image import Image
from easy_sm.project import Project


class EcrRegistry:
    """The account's private image registry."""

    def __init__(self, aws: Aws) -> None:
        self._aws = aws

    def uri(self, tag: str) -> str:
        """'churn:abc' → '<account>.dkr.ecr.<region>.amazonaws.com/churn:abc'."""
        return f"{self._aws.account}.dkr.ecr.{self._aws.region}.amazonaws.com/{tag}"

    def has(self, tag: str) -> bool:
        """Read-only: is this exact tag already in ECR?"""
        ecr = self._aws.client("ecr")
        repository, image_tag = tag.split(":")
        try:
            ecr.describe_images(repositoryName=repository, imageIds=[{"imageTag": image_tag}])
            return True
        except (ecr.exceptions.ImageNotFoundException, ecr.exceptions.RepositoryNotFoundException):
            return False

    def push(self, tag: str, docker: Docker) -> None:
        """Push a local image unless that tag is already there."""
        if self.has(tag):
            return
        ecr = self._aws.client("ecr")
        repository = tag.split(":")[0]
        try:
            ecr.describe_repositories(repositoryNames=[repository])
        except ecr.exceptions.RepositoryNotFoundException:
            # Tags are content hashes, so one can never be reused for different code.
            ecr.create_repository(repositoryName=repository, imageTagMutability="IMMUTABLE")
        auth = ecr.get_authorization_token()["authorizationData"][0]
        user, password = base64.b64decode(auth["authorizationToken"]).decode().split(":", 1)
        docker.push(tag, self.uri(tag), user, password)


@dataclass(frozen=True)
class ReadyImage:
    """An image a container or job can use, or, from a dry run, the one it would use."""

    tag: str
    uri: str = ""  # in ECR; empty for local runs
    plan: dict[str, Any] = field(default_factory=dict)  # dry runs only: what would be built and pushed


class ImagePublisher(ABC):
    def __init__(self, project: Project, docker: Docker) -> None:
        self._project = project
        self._docker = docker

    @staticmethod
    def choose(dry_run: bool, project: Project, docker: Docker) -> "ImagePublisher":
        return DryRunPublisher(project, docker) if dry_run else EcrPublisher(project, docker)

    @abstractmethod
    def build(self) -> ReadyImage:
        """The image for a container on this machine."""

    @abstractmethod
    def publish(self, aws: Aws) -> ReadyImage:
        """The image for SageMaker, in ECR."""


class EcrPublisher(ImagePublisher):
    """Does the work, skipping what is already done."""

    def build(self) -> ReadyImage:
        self._project.lock()
        image = Image.of(self._project)
        image.build(self._docker)
        return ReadyImage(image.tag)

    def publish(self, aws: Aws) -> ReadyImage:
        tag = self.build().tag
        registry = EcrRegistry(aws)
        registry.push(tag, self._docker)
        return ReadyImage(tag, registry.uri(tag))


class DryRunPublisher(ImagePublisher):
    """Read-only: never runs uv lock, docker build or docker push."""

    def build(self) -> ReadyImage:
        try:
            image = Image.of(self._project)
        except ImageError as e:
            raise ImageError(f"{e} (--dry-run never runs uv lock; run 'uv lock' or 'easy_sm build' first)") from e
        exists = image.exists(self._docker)
        return ReadyImage(image.tag, plan={"tag": image.tag, "build": None if exists is None else not exists})

    def publish(self, aws: Aws) -> ReadyImage:
        image, registry = self.build(), EcrRegistry(aws)
        uri = registry.uri(image.tag)
        return ReadyImage(image.tag, uri, {**image.plan, "uri": uri, "push": not registry.has(image.tag)})
