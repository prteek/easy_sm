"""Job listing, inspecting and data upload plans, built without calling AWS."""

from datetime import UTC, datetime, timedelta

import boto3
import pytest

from easy_sm.aws import Aws
from easy_sm.errors import EasySmError
from easy_sm.jobs import Job, JobRepository, ProcessingJob, TrainingJob

T0 = datetime(2026, 11, 4, 12, 0, 0, tzinfo=UTC)
AWS = Aws(boto3.Session(region_name="eu-west-1"), account="123")  # never called here


def rows(jobs: list[Job], limit: int = 10) -> list[dict]:
    return [job.row(T0) for job in JobRepository(AWS, "churn").newest(jobs, limit)]


def training(name, minutes_ago, status="Completed", ran_for=6):
    created = T0 - timedelta(minutes=minutes_ago)
    end = created + timedelta(minutes=ran_for) if status != "InProgress" else None
    description = {"TrainingJobName": name, "TrainingJobStatus": status, "CreationTime": created, "TrainingEndTime": end}
    return TrainingJob(AWS, name, description)


def processing(name, minutes_ago, status="Failed"):
    created = T0 - timedelta(minutes=minutes_ago)
    return ProcessingJob(AWS, name, {
        "ProcessingJobName": name, "ProcessingJobStatus": status, "CreationTime": created,
        "ProcessingEndTime": created + timedelta(seconds=90),
    })  # fmt: skip


@pytest.mark.parametrize(("seconds", "text"), [(None, "-"), (45, "0m 45s"), (372, "6m 12s"), (3780, "1h 03m")])
def test_format_duration(seconds, text):
    assert Job.format_duration(seconds) == text


def test_jobs_of_both_kinds_are_merged_newest_first():
    table = rows([training("churn-20261104-110000-aaaaaaaaaaaa", 60), processing("churn-20261104-113000-bbbbbbbbbbbb", 30)])
    assert [(r["kind"], r["status"]) for r in table] == [("run", "Failed"), ("train", "Completed")]
    assert table[0]["duration"] == "1m 30s"


def test_other_apps_jobs_are_left_out():
    assert rows([training("churn-v2-20261104-110000-aaaaaaaaaaaa", 5)]) == []


def test_running_job_duration_counts_up_to_now():
    table = rows([training("churn-20261104-115000-aaaaaaaaaaaa", 10, "InProgress")])
    assert table[0]["duration"] == "10m 00s"


def test_limit_keeps_the_newest():
    jobs = [training(f"churn-20261104-1{i}0000-aaaaaaaaaaaa", 100 - i) for i in range(5)]
    assert [r["name"] for r in rows(jobs, limit=2)] == ["churn-20261104-140000-aaaaaaaaaaaa", "churn-20261104-130000-aaaaaaaaaaaa"]


def test_inspect_processing_job_shows_command_and_env_names_not_values():
    job = {
        "ProcessingJobName": "j", "ProcessingJobStatus": "Failed", "CreationTime": T0,
        "ProcessingEndTime": T0 + timedelta(seconds=72),
        "ProcessingResources": {"ClusterConfig": {"InstanceType": "ml.t3.medium", "InstanceCount": 1}},
        "AppSpecification": {"ImageUri": "img", "ContainerArguments": ["run", "clean.py", "--date", "x"]},
        "Environment": {"TOKEN": "secret", "LOG_LEVEL": "debug"},
        "FailureReason": "AlgorithmError: , exit code: 3",
    }  # fmt: skip
    lines = dict(ProcessingJob(AWS, "j", job).inspect_lines(T0))
    assert lines["command"] == "clean.py --date x"
    assert lines["env"] == "LOG_LEVEL, TOKEN"  # names only: values could be sensitive
    assert lines["duration"] == "1m 12s"
    assert lines["failure"].endswith("exit code: 3")


def test_inspect_training_status_shows_the_detail_only_when_it_adds_something():
    base = {
        "TrainingJobName": "j", "CreationTime": T0, "TrainingEndTime": T0,
        "ResourceConfig": {"InstanceType": "ml.m5.large", "InstanceCount": 1},
        "AlgorithmSpecification": {"TrainingImage": "img"},
        "InputDataConfig": [{"DataSource": {"S3DataSource": {"S3Uri": "s3://b/in"}}}],
    }  # fmt: skip
    failed = dict(TrainingJob(AWS, "j", {**base, "TrainingJobStatus": "Failed", "SecondaryStatus": "Failed"}).inspect_lines(T0))
    running = dict(TrainingJob(AWS, "j", {**base, "TrainingJobStatus": "InProgress", "SecondaryStatus": "Training"}).inspect_lines(T0))
    assert failed["status"] == "Failed"
    assert running["status"] == "InProgress (Training)"


def test_inspect_training_job_shows_env_names_not_values():
    job = {
        "TrainingJobName": "j", "TrainingJobStatus": "Completed", "CreationTime": T0, "TrainingEndTime": T0,
        "ResourceConfig": {"InstanceType": "ml.m5.large", "InstanceCount": 1},
        "AlgorithmSpecification": {"TrainingImage": "img"},
        "InputDataConfig": [{"DataSource": {"S3DataSource": {"S3Uri": "s3://b/in"}}}],
        "Environment": {"TOKEN": "secret", "OMP_NUM_THREADS": "4"},
    }  # fmt: skip
    assert dict(TrainingJob(AWS, "j", job).inspect_lines(T0))["env"] == "OMP_NUM_THREADS, TOKEN"


# --- what a job can and can't do ---


def test_the_repository_knows_every_kind_of_job():
    """A new Job subclass that isn't listed here would never be found by jobs ls or inspect."""
    assert set(JobRepository.KINDS) == set(Job.__subclasses__())


@pytest.mark.parametrize("job", [training("j", 5, "Failed"), training("j", 5, "InProgress"), processing("j", 5, "Completed")])
def test_only_a_completed_training_job_has_a_model(job):
    with pytest.raises(EasySmError, match="j has no usable model: only completed training jobs do"):
        _ = job.model_data


def test_a_completed_training_jobs_model_is_its_tarball():
    job = training("j", 5)
    job.description["ModelArtifacts"] = {"S3ModelArtifacts": "s3://b/model.tar.gz"}
    assert job.model_data == "s3://b/model.tar.gz"


@pytest.mark.parametrize("job", [training("j", 5, "Completed"), processing("j", 5, "Failed")])
def test_only_a_job_in_progress_can_be_stopped(job):
    with pytest.raises(EasySmError, match=f"j is {job.status}; only InProgress jobs can be stopped"):
        job.stop()
