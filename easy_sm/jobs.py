"""SageMaker training and processing jobs: describing a new one, starting it, and working with existing ones."""

import re
import sys
import time
from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, ClassVar, TextIO

from botocore.exceptions import ClientError

from easy_sm.aws import Aws, ResourceName
from easy_sm.errors import CloudError, EasySmError, InvalidValue
from easy_sm.publishing import ImagePublisher, ReadyImage

# --- jobs that exist ---


class Job(ABC):
    """A job in SageMaker. description is SageMaker's own, as of the last refresh(). The two kinds
    of job answer the same questions under different names; each subclass says which names."""

    kind: ClassVar[str]  # the easy_sm command that starts it
    prefix: ClassVar[str]  # what SageMaker puts before JobName, JobStatus and EndTime

    def __init__(self, aws: Aws, name: str, description: dict[str, Any] | None = None) -> None:
        self._aws = aws
        self.name = name
        self.description = description or {}

    # --- what each kind does its own way ---

    @classmethod
    @abstractmethod
    def create(cls, aws: Aws, request: dict[str, Any]) -> None: ...

    @classmethod
    @abstractmethod
    def summaries(cls, aws: Aws, query: dict[str, Any]) -> list[dict[str, Any]]:
        """SageMaker's list of jobs of this kind: enough for row(), not for inspect_lines()."""

    @abstractmethod
    def _describe(self) -> dict[str, Any]: ...

    @abstractmethod
    def _stop(self) -> None: ...

    @abstractmethod
    def _details(self, tags: Mapping[str, str]) -> list[tuple[str, str]]:
        """The inspect lines that only this kind has."""

    # --- its state ---

    def refresh(self) -> None:
        self.description = self._describe()

    @property
    def status(self) -> str:
        return self.description[f"{self.prefix}JobStatus"]

    @property
    def detail(self) -> str:
        """What it is doing within its status, e.g. Downloading."""
        return self.description.get("SecondaryStatus") or ""

    @property
    def created(self) -> datetime:
        return self.description["CreationTime"]

    @property
    def finished(self) -> bool:
        return self.status in {"Completed", "Failed", "Stopped"}

    def duration(self, now: datetime) -> str:
        """How long it ran, or has been running."""
        end = self.description.get(f"{self.prefix}EndTime") or now
        return self.format_duration((end - self.created).total_seconds())

    @staticmethod
    def format_duration(seconds: float | None) -> str:
        """372 → '6m 12s', 3780 → '1h 03m'."""
        if seconds is None:
            return "-"
        seconds = int(seconds)
        if seconds >= 3600:
            return f"{seconds // 3600}h {seconds % 3600 // 60:02d}m"
        return f"{seconds // 60}m {seconds % 60:02d}s"

    @property
    def model_data(self) -> str:
        """The S3 path of the model it trained. SageMaker records a path even for failed jobs, so
        the status decides, as for deploy."""
        raise EasySmError(f"{self.name} has no usable model: only completed training jobs do")

    def tags(self) -> dict[str, str]:
        """The tags easy_sm put on it. Only training jobs get any."""
        return {}

    # --- showing it ---

    def row(self, now: datetime) -> dict[str, Any]:
        """Its line in `jobs ls`."""
        return {"name": self.name, "kind": self.kind, "status": self.status, "created": self.created,
                "duration": self.duration(now)}  # fmt: skip

    def inspect_lines(self, now: datetime, tags: Mapping[str, str] | None = None) -> list[tuple[str, str]]:
        """The label/value pairs `jobs inspect` prints."""
        detail = f" ({self.detail})" if self.detail not in ("", self.status) else ""
        lines = [
            ("name", self.name),
            ("kind", self.kind),
            ("status", self.status + detail),
            *self._details(tags or {}),
            ("created", f"{self.created:%Y-%m-%d %H:%M:%S}"),
            ("duration", self.duration(now)),
        ]
        if self.description.get("FailureReason"):
            lines.append(("failure", self.description["FailureReason"]))
        return lines

    def _env_names(self) -> str:
        """Names only: values could be sensitive."""
        return ", ".join(sorted(self.description.get("Environment", {}))) or "-"

    # --- acting on it ---

    def stop(self) -> None:
        if self.status != "InProgress":
            raise EasySmError(f"{self.name} is {self.status}; only InProgress jobs can be stopped")
        self._stop()

    def require_completed(self) -> None:
        if self.status != "Completed":
            raise EasySmError(f"{self.name} {self.status}: {self.description.get('FailureReason', '')}")

    def follow(self, show_logs: bool, poll: float = 5.0, log_out: TextIO = sys.stderr) -> None:
        """Wait for it to finish, printing status changes to stderr and (optionally) its logs to log_out."""
        positions: dict[str, str] = {}
        last = ""
        while True:
            self.refresh()
            if show_logs:
                label = f"{self.status} {self.detail}".strip()
                if label != last:
                    print(f"[status] {label}", file=sys.stderr)
                    last = label
                self._print_new_logs(positions, log_out)
            if self.finished:
                if show_logs:  # lines written just before the end
                    self._print_new_logs(positions, log_out)
                return
            time.sleep(poll)

    def _print_new_logs(self, positions: dict[str, str], log_out: TextIO) -> None:
        for line in self.new_log_lines(positions):
            print(line, file=log_out, flush=True)

    def new_log_lines(self, positions: dict[str, str]) -> Iterator[str]:
        """Lines logged since the last call, as '[host] message'. positions remembers how far each
        log stream was read; start with an empty dict to get every line."""
        logs = self._aws.client("logs")
        group = f"/aws/sagemaker/{self.prefix}Jobs"
        try:
            streams = logs.describe_log_streams(logGroupName=group, logStreamNamePrefix=f"{self.name}/")
        except logs.exceptions.ResourceNotFoundException:
            return  # no logs yet: the job hasn't started its container
        for stream in streams["logStreams"]:
            stream_name = stream["logStreamName"]
            while True:
                query = {"logGroupName": group, "logStreamName": stream_name, "startFromHead": True}
                if stream_name in positions:
                    query["nextToken"] = positions[stream_name]
                page = logs.get_log_events(**query)
                for event in page["events"]:
                    yield f"[{self.host_of(stream_name)}] {event['message']}"
                if page["nextForwardToken"] == positions.get(stream_name):
                    break  # no newer events
                positions[stream_name] = page["nextForwardToken"]

    @staticmethod
    def host_of(stream: str) -> str:
        """'churn-…-a1b2/algo-1-1730000000' → 'algo-1'."""
        return stream.split("/", 1)[-1].rsplit("-", 1)[0]


class TrainingJob(Job):
    kind = "train"
    prefix = "Training"

    MODEL_TAG: ClassVar[str] = "easy_sm:model"
    COMMIT_TAG: ClassVar[str] = "easy_sm:git-commit"

    @classmethod
    def create(cls, aws: Aws, request: dict[str, Any]) -> None:
        aws.client("sagemaker").create_training_job(**request)

    @classmethod
    def summaries(cls, aws: Aws, query: dict[str, Any]) -> list[dict[str, Any]]:
        return aws.client("sagemaker").list_training_jobs(**query)["TrainingJobSummaries"]

    def _describe(self) -> dict[str, Any]:
        return self._aws.client("sagemaker").describe_training_job(TrainingJobName=self.name)

    def _stop(self) -> None:
        self._aws.client("sagemaker").stop_training_job(TrainingJobName=self.name)

    @property
    def model_data(self) -> str:
        if self.status != "Completed":
            return super().model_data  # raises
        return self.description["ModelArtifacts"]["S3ModelArtifacts"]

    @property
    def image_uri(self) -> str:
        return self.description["AlgorithmSpecification"]["TrainingImage"]

    def tags(self) -> dict[str, str]:
        arn = self.description["TrainingJobArn"]
        tags = self._aws.client("sagemaker").list_tags(ResourceArn=arn, MaxResults=50)["Tags"]
        return {t["Key"]: t["Value"] for t in tags}

    def _details(self, tags: Mapping[str, str]) -> list[tuple[str, str]]:
        job, resources = self.description, self.description["ResourceConfig"]
        return [
            ("instance", f"{resources['InstanceType']} × {resources['InstanceCount']}"),
            ("image", self.image_uri),
            ("env", self._env_names()),
            ("input", job["InputDataConfig"][0]["DataSource"]["S3DataSource"]["S3Uri"]),
            ("model", job.get("ModelArtifacts", {}).get("S3ModelArtifacts", "-")),
            ("model name", tags.get(self.MODEL_TAG, "-")),
            ("commit", tags.get(self.COMMIT_TAG, "-")),
        ]


class ProcessingJob(Job):
    kind = "run"
    prefix = "Processing"

    @classmethod
    def create(cls, aws: Aws, request: dict[str, Any]) -> None:
        aws.client("sagemaker").create_processing_job(**request)

    @classmethod
    def summaries(cls, aws: Aws, query: dict[str, Any]) -> list[dict[str, Any]]:
        return aws.client("sagemaker").list_processing_jobs(**query)["ProcessingJobSummaries"]

    def _describe(self) -> dict[str, Any]:
        return self._aws.client("sagemaker").describe_processing_job(ProcessingJobName=self.name)

    def _stop(self) -> None:
        self._aws.client("sagemaker").stop_processing_job(ProcessingJobName=self.name)

    def _details(self, tags: Mapping[str, str]) -> list[tuple[str, str]]:
        job, cluster = self.description, self.description["ProcessingResources"]["ClusterConfig"]
        inputs = job.get("ProcessingInputs") or [{}]
        outputs = job.get("ProcessingOutputConfig", {}).get("Outputs") or [{}]
        return [
            ("instance", f"{cluster['InstanceType']} × {cluster['InstanceCount']}"),
            ("image", job["AppSpecification"]["ImageUri"]),
            ("command", " ".join(job["AppSpecification"].get("ContainerArguments", [])[1:])),
            ("env", self._env_names()),
            ("input", inputs[0].get("S3Input", {}).get("S3Uri", "-")),
            ("output", outputs[0].get("S3Output", {}).get("S3Uri", "-")),
        ]


class JobRepository:
    """The jobs of one app, both kinds together."""

    KINDS: ClassVar[tuple[type[Job], ...]] = (TrainingJob, ProcessingJob)

    def __init__(self, aws: Aws, app: str) -> None:
        self._aws = aws
        self._app = app

    def find(self, name: str) -> Job:
        """The job with this name. Both kinds share easy_sm's naming, so ask for each in turn."""
        for kind in self.KINDS:
            job = kind(self._aws, name)
            try:
                job.refresh()
                return job
            except ClientError as e:
                error = e
        raise CloudError(f"No training or processing job named {name}") from error

    def recent(self, limit: int) -> list[Job]:
        """This app's newest jobs."""
        query = {"NameContains": f"{self._app}-", "SortBy": "CreationTime", "SortOrder": "Descending",
                 "MaxResults": 100}  # fmt: skip
        jobs = [
            kind(self._aws, summary[f"{kind.prefix}JobName"], summary)
            for kind in self.KINDS
            for summary in kind.summaries(self._aws, query)
        ]
        return self.newest(jobs, limit)

    def newest(self, jobs: Iterable[Job], limit: int) -> list[Job]:
        """This app's jobs among these, newest first."""
        own = [job for job in jobs if ResourceName.belongs_to(job.name, self._app)]
        return sorted(own, key=lambda job: job.created, reverse=True)[:limit]

    def latest_trained(self, model: str | None = None) -> str:
        """Name of the newest completed training job, of one [models.NAME] if given."""
        if model:
            results = self._aws.client("sagemaker").search(**self.search_request(model))["Results"]
            names = [r["TrainingJob"]["TrainingJobName"] for r in results]
            problem = f"No completed training job of model '{model}'. Run 'easy_sm train --model {model}' first."
        else:
            query = {"NameContains": f"{self._app}-", "StatusEquals": "Completed", "SortBy": "CreationTime",
                     "SortOrder": "Descending", "MaxResults": 50}  # fmt: skip
            names = [job["TrainingJobName"] for job in TrainingJob.summaries(self._aws, query)]
            problem = f"No completed training job for '{self._app}'. Run 'easy_sm train' first."
        name = ResourceName.first_of_app(names, self._app)
        if not name:
            raise CloudError(problem)
        return name

    @staticmethod
    def search_request(model: str) -> dict[str, Any]:
        """Search request for the newest completed training jobs tagged with this model. Search is
        the only SageMaker list call that filters on tags."""
        return {
            "Resource": "TrainingJob",
            "SearchExpression": {"Filters": [
                {"Name": f"Tags.{TrainingJob.MODEL_TAG}", "Operator": "Equals", "Value": model},
                {"Name": "TrainingJobStatus", "Operator": "Equals", "Value": "Completed"},
            ]},
            "SortBy": "CreationTime", "SortOrder": "Descending", "MaxResults": 50,
        }  # fmt: skip


# --- jobs to start ---


@dataclass(frozen=True, kw_only=True)
class JobSpec(ABC):
    """What a new job should do. The image, name and role are added when it is launched."""

    instance: str
    timeout: int  # seconds
    env: Mapping[str, str] = field(default_factory=dict)

    job_class: ClassVar[type[Job]]
    VOLUME_GB: ClassVar[int] = 30

    @abstractmethod
    def request(self, name: str, image_uri: str, role: str) -> dict[str, Any]:
        """The boto3 request that creates it."""

    @staticmethod
    def parse_timeout(text: str) -> int:
        """'90m' → 5400 seconds. Units: s, m, h, d; a plain number is seconds."""
        match = re.fullmatch(r"(\d+)([smhd]?)", text.strip())
        if not match or int(match.group(1)) == 0:
            raise InvalidValue(f"Invalid timeout '{text}': use e.g. 3600, 90m, 2h or 1d")
        return int(match.group(1)) * {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400}[match.group(2)]


@dataclass(frozen=True, kw_only=True)
class TrainingSpec(JobSpec):
    count: int
    input: str
    output: str
    tags: Mapping[str, str] = field(default_factory=dict)

    job_class = TrainingJob

    @staticmethod
    def lineage_tags(model: str | None, commit: str | None) -> dict[str, str]:
        """Which [models.NAME] it trains and which code. Unknowns are left out."""
        tags = {TrainingJob.MODEL_TAG: model, TrainingJob.COMMIT_TAG: commit}
        return {key: value for key, value in tags.items() if value}

    def request(self, name: str, image_uri: str, role: str) -> dict[str, Any]:
        source = {"S3DataType": "S3Prefix", "S3Uri": self.input, "S3DataDistributionType": "FullyReplicated"}
        request: dict[str, Any] = {
            "TrainingJobName": name,
            "RoleArn": role,
            "AlgorithmSpecification": {"TrainingImage": image_uri, "TrainingInputMode": "File"},
            # the channel's data appears as /opt/ml/input/data/training
            "InputDataConfig": [{"ChannelName": "training", "DataSource": {"S3DataSource": source}}],
            "OutputDataConfig": {"S3OutputPath": self.output},
            "ResourceConfig": {
                "InstanceType": self.instance, "InstanceCount": self.count, "VolumeSizeInGB": self.VOLUME_GB,
            },
            "StoppingCondition": {"MaxRuntimeInSeconds": self.timeout},
        }  # fmt: skip
        if self.env:
            request["Environment"] = dict(self.env)
        if self.tags:
            request["Tags"] = [{"Key": key, "Value": value} for key, value in self.tags.items()]
        return request


@dataclass(frozen=True, kw_only=True)
class ProcessingSpec(JobSpec):
    program: Sequence[str]
    input: str | None = None
    output: str | None = None

    job_class = ProcessingJob
    ENV_VALUE_MAX: ClassVar[int] = 256  # SageMaker's limit for processing jobs

    def __post_init__(self) -> None:
        for key, value in self.env.items():
            if len(value) > self.ENV_VALUE_MAX:
                raise InvalidValue(f"--env {key}: SageMaker allows at most {self.ENV_VALUE_MAX} characters")

    @staticmethod
    def parse_env(pairs: Iterable[str]) -> dict[str, str]:
        """['A=1', 'B=x=y'] → {'A': '1', 'B': 'x=y'}. Values may contain '=' or be empty."""
        env: dict[str, str] = {}
        for pair in pairs:
            key, sep, value = pair.partition("=")
            if not sep or not key:
                raise InvalidValue(f"--env '{pair}' must look like KEY=VALUE")
            env[key] = value
        return env

    def request(self, name: str, image_uri: str, role: str) -> dict[str, Any]:
        cluster = {"InstanceType": self.instance, "InstanceCount": 1, "VolumeSizeInGB": self.VOLUME_GB}
        request: dict[str, Any] = {
            "ProcessingJobName": name,
            "RoleArn": role,
            "AppSpecification": {"ImageUri": image_uri, "ContainerArguments": ["run", *self.program]},
            "ProcessingResources": {"ClusterConfig": cluster},
            "StoppingCondition": {"MaxRuntimeInSeconds": self.timeout},
        }
        if self.env:
            request["Environment"] = dict(self.env)
        if self.input:  # the folders are the same as in run --local
            source = {"S3Uri": self.input, "LocalPath": "/opt/ml/processing/input", "S3DataType": "S3Prefix",
                      "S3InputMode": "File"}  # fmt: skip
            request["ProcessingInputs"] = [{"InputName": "input", "S3Input": source}]
        if self.output:
            target = {"S3Uri": self.output, "LocalPath": "/opt/ml/processing/output", "S3UploadMode": "EndOfJob"}
            request["ProcessingOutputConfig"] = {"Outputs": [{"OutputName": "output", "S3Output": target}]}
        return request


@dataclass(frozen=True)
class PreparedJob:
    """A job ready to start: its image is where SageMaker can get it, and its request is complete."""

    job: Job
    image: ReadyImage
    request: dict[str, Any]


class JobLauncher:
    """Takes any JobSpec from description to running job. With a DryRunPublisher, prepare() changes nothing."""

    def __init__(self, aws: Aws, publisher: ImagePublisher, role: str) -> None:
        self._aws = aws
        self._publisher = publisher
        self._role = role

    def prepare(self, spec: JobSpec) -> PreparedJob:
        image = self._publisher.publish(self._aws)
        name = str(ResourceName.for_job(image.tag, datetime.now(UTC)))
        return PreparedJob(spec.job_class(self._aws, name), image, spec.request(name, image.uri, self._role))

    def start(self, prepared: PreparedJob) -> Job:
        prepared.job.create(self._aws, prepared.request)
        return prepared.job
