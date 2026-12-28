"""The AWS account easy_sm works in, paths in S3, and the names it gives to SageMaker resources."""

import re
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from functools import cached_property
from pathlib import Path
from typing import Any, ClassVar

import boto3
from botocore.exceptions import ClientError

from easy_sm.errors import CloudError


class Aws:
    """One region of one account. Credentials are never chosen by easy_sm: boto3 finds them exactly
    like the AWS CLI (access keys in the environment, AWS_PROFILE, OIDC, ~/.aws, instance role).
    `easy_sm env` shows which account and source that gave."""

    def __init__(self, session: boto3.Session, account: str | None = None) -> None:
        self._session = session
        self._account = account

    @classmethod
    def connect(cls, region: str | None) -> "Aws":
        session = boto3.Session(**cls.session_options(region))
        if not session.region_name:
            raise CloudError("No AWS region: set [aws] region in easy_sm.toml or AWS_REGION")
        return cls(session)

    @staticmethod
    def session_options(region: str | None) -> dict[str, str]:
        return {"region_name": region} if region else {}

    @property
    def region(self) -> str:
        return self._session.region_name

    @cached_property
    def account(self) -> str:
        """Asked from AWS the first time it's needed, then remembered."""
        return self._account or self.client("sts").get_caller_identity()["Account"]

    @property
    def default_bucket(self) -> str:
        """The bucket the SageMaker SDK and console use by default."""
        return f"sagemaker-{self.region}-{self.account}"

    def client(self, service: str) -> Any:
        return self._session.client(service)

    # --- credentials ---

    @property
    def credential_source(self) -> str | None:
        """Where boto3 found the credentials; None if it found none."""
        found = self._session.get_credentials()
        if found is None:
            return None
        if found.method == "shared-credentials-file":
            return f"{found.method}, profile {self._session.profile_name}"
        return found.method

    @classmethod
    def container_credentials(cls, region: str | None) -> dict[str, str]:
        """The credentials this shell is using, for a local container. Empty if there are none, so
        local runs work without AWS (and without a region, unlike connect())."""
        try:
            session = boto3.Session(**cls.session_options(region))
            found = session.get_credentials()
            if found is None:
                return {}
            frozen = found.get_frozen_credentials()  # also refreshes SSO/assumed-role credentials if needed
        except Exception as e:  # noqa: BLE001 - an expired SSO login must not break local runs
            print(f"No AWS credentials passed to the container ({type(e).__name__}: {e})", file=sys.stderr)
            return {}
        return cls.credential_env(frozen.access_key, frozen.secret_key, frozen.token, session.region_name)

    @staticmethod
    def credential_env(access_key: str, secret_key: str, token: str | None, region: str | None) -> dict[str, str]:
        """The environment variables any AWS SDK in the container reads, for one set of credentials."""
        env = {"AWS_ACCESS_KEY_ID": access_key, "AWS_SECRET_ACCESS_KEY": secret_key}
        if token:
            env["AWS_SESSION_TOKEN"] = token  # temporary credentials (SSO, assumed role, OIDC)
        if region:
            env["AWS_REGION"] = env["AWS_DEFAULT_REGION"] = region
        return env


@dataclass(frozen=True)
class S3Path:
    """A folder or file in S3: s3://bucket/key."""

    uri: str

    def __post_init__(self) -> None:
        if not self.uri.startswith("s3://"):
            raise CloudError(f"'{self.uri}' is not an S3 path (s3://bucket/folder)")

    @property
    def bucket(self) -> str:
        return self.uri.removeprefix("s3://").partition("/")[0]

    @property
    def key(self) -> str:
        return self.uri.removeprefix("s3://").partition("/")[2]

    @classmethod
    def default(cls, aws: Aws, app: str, folder: str, create: bool = True) -> "S3Path":
        """s3://sagemaker-<region>-<account>/<app>/<folder>, creating the bucket if needed (not for --dry-run)."""
        path = cls(f"s3://{aws.default_bucket}/{app}/{folder}")
        if create:
            path.ensure_bucket(aws)
        return path

    def require_data(self, aws: Aws, hint: str) -> None:
        """Fail now, not minutes later on a paid instance, if nothing is there. hint says how to fix it."""
        found = aws.client("s3").list_objects_v2(Bucket=self.bucket, Prefix=self.key, MaxKeys=1).get("KeyCount", 0)
        if not found:
            raise CloudError(f"No data at {self.uri}. {hint}")

    def ensure_bucket(self, aws: Aws) -> None:
        """Create the bucket if it doesn't exist."""
        s3 = aws.client("s3")
        try:
            s3.head_bucket(Bucket=self.bucket)
        except ClientError:
            location = {} if aws.region == "us-east-1" else {
                "CreateBucketConfiguration": {"LocationConstraint": aws.region}
            }
            s3.create_bucket(Bucket=self.bucket, **location)

    def upload_plan(self, folder: Path) -> list[tuple[Path, str]]:
        """(file, key) for every file under folder, skipping hidden files like the image does."""
        prefix = self.key.rstrip("/")
        plan = []
        for path in sorted(folder.rglob("*")):
            relative = path.relative_to(folder)
            if path.is_file() and not any(part.startswith(".") for part in relative.parts):
                plan.append((path, f"{prefix}/{relative.as_posix()}" if prefix else relative.as_posix()))
        return plan

    def upload(self, aws: Aws, plan: list[tuple[Path, str]]) -> None:
        s3 = aws.client("s3")
        for path, key in plan:
            print(f"upload {path} → s3://{self.bucket}/{key}", file=sys.stderr)
            s3.upload_file(str(path), self.bucket, key)


@dataclass(frozen=True)
class ResourceName:
    """<prefix>-YYYYMMDD-HHMMSS-<image hash>: the name of a job, model or endpoint config. Sortable, unique
    per run, and the hash says which code ran. Long prefixes are shortened to fit."""

    prefix: str
    image_hash: str
    when: datetime

    MAX_LENGTH: ClassVar[int] = 63  # SageMaker's limit; also: only letters, digits and hyphens

    def __str__(self) -> str:
        suffix = f"-{self.when:%Y%m%d-%H%M%S}-{self.image_hash}"
        return self.prefix[: self.MAX_LENGTH - len(suffix)] + suffix

    @classmethod
    def for_job(cls, tag: str, when: datetime) -> "ResourceName":
        """'churn:a1b2c3d4e5f6' → 'churn-20261104-153000-a1b2c3d4e5f6'. App names are at most 32
        characters, so a job's name always has its whole app name."""
        app, image_hash = tag.split(":")
        return cls(app, image_hash, when)

    @classmethod
    def for_variant(cls, endpoint: str, variant: str, image_hash: str, when: datetime) -> "ResourceName":
        """Model name of one variant: both the endpoint and the variant stay recognisable."""
        return cls(f"{endpoint[:30]}-{variant}"[:40], image_hash, when)

    @staticmethod
    def belongs_to(name: str, app: str) -> bool:
        """True for names easy_sm created for this app. Other apps whose names merely start the same
        way (churn vs churn-v2) don't match."""
        return re.fullmatch(rf"{re.escape(app)}-\d{{8}}-\d{{6}}-[0-9a-f]{{12}}", name) is not None

    @classmethod
    def first_of_app(cls, names: Iterable[str], app: str) -> str | None:
        """The first name that belongs to this app: the newest, if names are sorted newest first."""
        return next((name for name in names if cls.belongs_to(name, app)), None)
