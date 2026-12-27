"""What the 3.1.1 refactor must not change: whole AWS requests, whole docker commands, exit codes.

Other tests check the one field they explain. These compare everything, so a field that is lost,
renamed or added shows up. If an expected value here has to change, users will see a change too.
"""

import json
from datetime import UTC, datetime

import boto3
import pytest
from typer.testing import CliRunner

from easy_sm.__main__ import app
from easy_sm.aws import Aws, ResourceName
from easy_sm.deployment import (
    Deployment,
    Hosting,
    InstanceHosting,
    ResolvedModel,
    ServerlessHosting,
    SingleModelDeployment,
    Variant,
    VariantsDeployment,
)  # fmt: skip
from easy_sm.endpoints import Endpoint
from easy_sm.image import Image
from easy_sm.jobs import ProcessingSpec, TrainingSpec

runner = CliRunner()
AWS = Aws(boto3.Session(region_name="eu-west-1"), account="123")  # never called here
WHEN = datetime(2026, 11, 4, 15, 30, 0, tzinfo=UTC)
HASH = "a1b2c3d4e5f6"
NAME = f"churn-20261104-153000-{HASH}"  # of the model and config of a deploy at WHEN
# No credentials, no role, and nothing read from this machine's AWS config.
NO_AWS = {
    "AWS_PROFILE": None, "AWS_ACCESS_KEY_ID": None, "AWS_SECRET_ACCESS_KEY": None, "AWS_SESSION_TOKEN": None,
    "AWS_CONFIG_FILE": "/dev/null", "AWS_SHARED_CREDENTIALS_FILE": "/dev/null",
    "AWS_EC2_METADATA_DISABLED": "true", "AWS_REGION": "eu-west-1", "SAGEMAKER_ROLE": None,
}  # fmt: skip


def model(data: str = "s3://b/model.tar.gz", image: str = f"acct.dkr.ecr/churn:{HASH}") -> ResolvedModel:
    return ResolvedModel(data=data, image_uri=image, source={})


def single(hosting: Hosting | None = None, env: dict[str, str] | None = None) -> Deployment:
    hosting = hosting or InstanceHosting("ml.m5.large")
    return SingleModelDeployment(endpoint="churn", role="role", env=env or {}, when=WHEN, model=model(), hosting=hosting)


def several(*variants: Variant) -> Deployment:
    return VariantsDeployment(endpoint="churn", role="role", env={}, when=WHEN, variants=variants)


def variant(name: str, weight: float, count: int = 1) -> Variant:
    return Variant(name, model(), InstanceHosting("ml.m5.large", count), weight)


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner.invoke(app, ["init", "--name", "churn"])
    (tmp_path / "uv.lock").write_text("version = 1\n")  # stands in for `uv lock`
    return tmp_path


# --- whole AWS requests ---


def test_whole_training_request():
    spec = TrainingSpec(
        instance="ml.m5.large", count=2, input="s3://b/in", output="s3://b/out", timeout=3600,
        env={"A": "1"}, tags={"easy_sm:model": "m"},
    )  # fmt: skip
    assert spec.request("job", "img", "role") == {
        "TrainingJobName": "job",
        "RoleArn": "role",
        "AlgorithmSpecification": {"TrainingImage": "img", "TrainingInputMode": "File"},
        "InputDataConfig": [{
            "ChannelName": "training",
            "DataSource": {"S3DataSource": {
                "S3DataType": "S3Prefix", "S3Uri": "s3://b/in", "S3DataDistributionType": "FullyReplicated",
            }},
        }],
        "OutputDataConfig": {"S3OutputPath": "s3://b/out"},
        "ResourceConfig": {"InstanceType": "ml.m5.large", "InstanceCount": 2, "VolumeSizeInGB": 30},
        "StoppingCondition": {"MaxRuntimeInSeconds": 3600},
        "Environment": {"A": "1"},
        "Tags": [{"Key": "easy_sm:model", "Value": "m"}],
    }  # fmt: skip


def test_whole_processing_request():
    spec = ProcessingSpec(
        instance="ml.t3.medium", program=["clean.py", "-x"], env={"A": "1"}, input="s3://b/in", output="s3://b/out",
        timeout=600,
    )  # fmt: skip
    assert spec.request("job", "img", "role") == {
        "ProcessingJobName": "job",
        "RoleArn": "role",
        "AppSpecification": {"ImageUri": "img", "ContainerArguments": ["run", "clean.py", "-x"]},
        "ProcessingResources": {
            "ClusterConfig": {"InstanceType": "ml.t3.medium", "InstanceCount": 1, "VolumeSizeInGB": 30}
        },
        "StoppingCondition": {"MaxRuntimeInSeconds": 600},
        "Environment": {"A": "1"},
        "ProcessingInputs": [{
            "InputName": "input",
            "S3Input": {"S3Uri": "s3://b/in", "LocalPath": "/opt/ml/processing/input",
                        "S3DataType": "S3Prefix", "S3InputMode": "File"},
        }],
        "ProcessingOutputConfig": {"Outputs": [{
            "OutputName": "output",
            "S3Output": {"S3Uri": "s3://b/out", "LocalPath": "/opt/ml/processing/output",
                         "S3UploadMode": "EndOfJob"},
        }]},
    }  # fmt: skip


def test_whole_model_request():
    assert single(env={"A": "1"}).model_requests() == [{
        "ModelName": NAME,
        "ExecutionRoleArn": "role",
        "PrimaryContainer": {"Image": f"acct.dkr.ecr/churn:{HASH}", "ModelDataUrl": "s3://b/model.tar.gz",
                             "Environment": {"A": "1"}},
    }]  # fmt: skip


def test_single_model_config_has_no_weight():
    assert single().config_request() == {
        "EndpointConfigName": NAME,
        "ProductionVariants": [{
            "VariantName": "AllTraffic", "ModelName": NAME, "InstanceType": "ml.m5.large", "InitialInstanceCount": 1,
        }],
    }  # fmt: skip


def test_whole_serverless_config():
    assert single(ServerlessHosting(memory=2048, concurrency=5)).config_request() == {
        "EndpointConfigName": NAME,
        "ProductionVariants": [{
            "VariantName": "AllTraffic", "ModelName": NAME,
            "ServerlessConfig": {"MemorySizeInMB": 2048, "MaxConcurrency": 5},
        }],
    }  # fmt: skip


def test_a_single_variant_keeps_its_own_name_and_weight():
    """--variants with one table is not the same request as a single-model deploy."""
    assert several(variant("control", 80, count=2)).config_request() == {
        "EndpointConfigName": NAME,
        "ProductionVariants": [{
            "VariantName": "control", "ModelName": f"churn-control-20261104-153000-{HASH}",
            "InstanceType": "ml.m5.large", "InitialInstanceCount": 2, "InitialVariantWeight": 80.0,
        }],
    }  # fmt: skip


def test_whole_traffic_request():
    assert Endpoint(AWS, "e").traffic_request({"control": 80.0, "treatment": 20.0}, {"control": 50}) == {
        "EndpointName": "e",
        "DesiredWeightsAndCapacities": [{"VariantName": "control", "DesiredWeight": 50.0}],
    }


# --- names and tags: a change here would hide existing jobs or rebuild existing images ---


def test_variant_model_name():
    assert str(ResourceName.for_variant("churn", "control", "a1b2c3d4e5f6", WHEN)) == "churn-control-20261104-153000-a1b2c3d4e5f6"


def test_image_hash_of_known_files():
    files = {"src/train.py": b"print(1)\n", "Dockerfile": b"FROM python:3.13-slim\n"}
    assert Image("churn", files).hash == "770f2db811d1"


# --- whole docker commands, through the CLI ---


def test_whole_train_local_command(project):
    result = runner.invoke(app, ["train", "--local", "--dry-run"], env=NO_AWS)
    plan = json.loads(result.stdout)
    root = project.resolve()
    assert plan["command"] == "train --local"
    assert plan["docker"] == [
        "docker", "run", "--rm", "--platform", "linux/amd64",
        "-v", f"{root}/data:/opt/ml/input/data/training:ro",
        "-v", f"{root}/.easy_sm/model:/opt/ml/model",
        "-v", f"{root}/.easy_sm/output:/opt/ml/output",
        plan["image"]["tag"], "train",
    ]  # fmt: skip


def test_whole_run_local_command(project):
    result = runner.invoke(app, ["run", "--local", "--dry-run", "--env", "A=1", "make", "x"], env=NO_AWS)
    plan = json.loads(result.stdout)
    root = project.resolve()
    assert plan["command"] == "run --local"
    assert plan["docker"] == [
        "docker", "run", "--rm", "--platform", "linux/amd64",
        "-v", f"{root}/data:/opt/ml/processing/input:ro",
        "-v", f"{root}/.easy_sm/output:/opt/ml/processing/output",
        "-e", "A=1",
        plan["image"]["tag"], "run", "make", "x",
    ]  # fmt: skip


# --- mistakes: a message on stderr, nothing on stdout, and the same exit code ---


@pytest.mark.parametrize(
    ("args", "code", "message"),
    [
        (["endpoints", "serve"], 2, "serve only runs locally"),
        (["endpoints", "traffic"], 2, "at least one --weight"),
        (["endpoints", "traffic", "--weight", "control"], 2, "NAME=NUMBER"),
        (["run", "--local", "--timeout", "2h", "make"], 2, "only apply to SageMaker jobs"),
        (["run", "clen.py"], 1, "clen.py not found"),
        (["run", "--env", "NOVALUE", "make"], 1, "KEY=VALUE"),
        (["run", "--timeout", "soon", "make"], 1, "Invalid timeout 'soon'"),
        (["train", "--local", "--input", "nowhere"], 1, "nowhere not found"),
        (["data", "upload", "nowhere"], 1, "nowhere not found"),
        (["endpoints", "deploy", "--latest"], 1, "No IAM role"),
        (["endpoints", "describe", "bad_name"], 1, "Invalid endpoint name"),
        # an unset shell variable must never delete the default endpoint
        (["endpoints", "delete", ""], 1, "Invalid endpoint name ''"),
        (["endpoints", "invoke", "-d", "@nofile.json"], 1, "nofile.json"),
        (["endpoints", "invoke", "--local", "--port", "1", "-d", "{}"], 1, "Nothing answering on port 1"),
        (["--config", "no.toml", "build"], 1, "no.toml not found"),
    ],
)
def test_mistakes_end_with_a_message_and_exit_code(project, args, code, message):
    result = runner.invoke(app, args, env=NO_AWS)
    assert (result.exit_code, result.stdout) == (code, "")
    assert message in result.stderr


@pytest.mark.parametrize("args", [["train"], ["jobs", "ls"], ["endpoints", "ls"], ["push", "--dry-run"]])
def test_an_error_from_boto3_is_a_message_not_a_traceback(project, args):
    result = runner.invoke(app, args, env=NO_AWS)
    assert (result.exit_code, result.stdout) == (1, "")
    assert result.stderr.strip() == "Unable to locate credentials"


def test_an_aws_error_is_json_with_format_json(project):
    result = runner.invoke(app, ["jobs", "ls", "--format", "json"], env=NO_AWS)
    assert json.loads(result.stderr) == {"error": "Unable to locate credentials", "code": 1}
