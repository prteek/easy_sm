"""Endpoint names, requests and outcomes, built without calling AWS."""

from datetime import UTC, datetime

import boto3
import pytest

from easy_sm.aws import Aws
from easy_sm.deployment import (
    Deployment,
    Hosting,
    InstanceHosting,
    ResolvedModel,
    ServerlessHosting,
    SingleModelDeployment,
)  # fmt: skip
from easy_sm.endpoints import Endpoint, EndpointDetails
from easy_sm.errors import CloudError

WHEN = datetime(2026, 11, 4, 15, 30, 0, tzinfo=UTC)
HASH = "a1b2c3d4e5f6"
AWS = Aws(boto3.Session(region_name="eu-west-1"), account="123")  # never called here


def model(data: str = "s3://b/model.tar.gz", image: str = f"acct.dkr.ecr/churn:{HASH}") -> ResolvedModel:
    return ResolvedModel(data=data, image_uri=image, source={})


def single(hosting: Hosting | None = None, env: dict[str, str] | None = None) -> Deployment:
    hosting = hosting or InstanceHosting("ml.m5.large")
    return SingleModelDeployment(endpoint="churn", role="role", env=env or {}, when=WHEN, model=model(), hosting=hosting)


@pytest.mark.parametrize("bad", ["-churn", "churn_model", "a" * 64])
def test_invalid_endpoint_names_are_rejected(bad):
    with pytest.raises(CloudError):
        Endpoint(AWS, bad)


def test_model_points_at_the_jobs_image_and_model_tarball():
    [request] = single().model_requests()
    assert request["PrimaryContainer"] == {"Image": f"acct.dkr.ecr/churn:{HASH}", "ModelDataUrl": "s3://b/model.tar.gz"}


def test_model_has_environment_only_when_env_is_given():
    assert "Environment" not in single().model_requests()[0]["PrimaryContainer"]
    [request] = single(env={"SAGEMAKER_MODEL_SERVER_WORKERS": "1"}).model_requests()
    assert request["PrimaryContainer"]["Environment"] == {"SAGEMAKER_MODEL_SERVER_WORKERS": "1"}


def test_instance_config_has_one_instance():
    variant = single(InstanceHosting("ml.m5.large")).config_request()["ProductionVariants"][0]
    assert variant["InstanceType"] == "ml.m5.large" and variant["InitialInstanceCount"] == 1
    assert "ServerlessConfig" not in variant


def test_serverless_config_has_memory_and_concurrency_but_no_instance():
    variant = single(ServerlessHosting(2048, 5)).config_request()["ProductionVariants"][0]
    assert variant["ServerlessConfig"] == {"MemorySizeInMB": 2048, "MaxConcurrency": 5}
    assert "InstanceType" not in variant


def test_serverless_memory_must_be_a_size_sagemaker_offers():
    with pytest.raises(ValueError, match="1024"):
        ServerlessHosting(1500, 5)


def test_in_service_on_the_new_config_is_success():
    assert Endpoint.problem_with({"EndpointStatus": "InService", "EndpointConfigName": "new"}, "new") is None


def test_in_service_on_the_old_config_means_the_update_rolled_back():
    problem = Endpoint.problem_with({"EndpointStatus": "InService", "EndpointConfigName": "old"}, "new")
    assert problem and "rolled back" in problem and "old" in problem


def test_failed_reports_the_reason():
    endpoint = {"EndpointStatus": "Failed", "EndpointConfigName": "new", "FailureReason": "ping failed"}
    assert Endpoint.problem_with(endpoint, "new") == "Failed: ping failed"


def test_image_hash_of_a_resolved_model():
    assert model(image=f"123.dkr.ecr.eu-west-1.amazonaws.com/churn:{HASH}").image_hash == HASH


def test_describe_shows_serverless_size():
    details = {
        "endpoint": {"EndpointName": "e", "EndpointStatus": "InService", "EndpointConfigName": "c",
                     "LastModifiedTime": WHEN},
        "variants": [{"variant": {"ServerlessConfig": {"MemorySizeInMB": 2048, "MaxConcurrency": 5}},
                      "model": {"PrimaryContainer": {"Image": "img", "ModelDataUrl": "s3://m"}}}],
    }  # fmt: skip
    assert ("size", "serverless, 2048 MB, max concurrency 5") in EndpointDetails(**details).lines()


def test_describe_shows_env_names_not_values():
    details = {
        "endpoint": {"EndpointName": "e", "EndpointStatus": "InService", "EndpointConfigName": "c",
                     "LastModifiedTime": WHEN},
        "variants": [{"variant": {"InstanceType": "ml.m5.large", "InitialInstanceCount": 1},
                      "model": {"PrimaryContainer": {"Image": "img", "Environment": {"TOKEN": "secret", "B": "1"}}}}],
    }  # fmt: skip
    assert dict(EndpointDetails(**details).lines())["env"] == "B, TOKEN"

