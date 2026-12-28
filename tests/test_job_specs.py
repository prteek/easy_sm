"""SageMaker requests and names, built without calling AWS."""

import pytest

from easy_sm.jobs import Job, JobSpec, ProcessingSpec, TrainingSpec


def training(**changes) -> TrainingSpec:
    values = {"instance": "ml.m5.large", "count": 1, "input": "s3://b/in", "output": "s3://b/out", "timeout": 3600}
    return TrainingSpec(**{**values, **changes})


def processing(**changes) -> ProcessingSpec:
    return ProcessingSpec(**{"instance": "ml.t3.medium", "program": ["x.py"], "timeout": 600, **changes})


@pytest.mark.parametrize(("text", "seconds"), [("3600", 3600), ("90m", 5400), ("2h", 7200), ("1d", 86400)])
def test_parse_timeout(text, seconds):
    assert JobSpec.parse_timeout(text) == seconds


@pytest.mark.parametrize("bad", ["0", "2 hours", "1.5h", ""])
def test_bad_timeouts_are_rejected(bad):
    with pytest.raises(ValueError):
        JobSpec.parse_timeout(bad)


def test_training_request_puts_data_in_the_training_channel():
    request = training(count=2).request("job", "img", "role")
    channel = request["InputDataConfig"][0]
    assert channel["ChannelName"] == "training"  # → /opt/ml/input/data/training
    assert channel["DataSource"]["S3DataSource"]["S3Uri"] == "s3://b/in"
    assert request["ResourceConfig"]["InstanceCount"] == 2
    assert request["StoppingCondition"] == {"MaxRuntimeInSeconds": 3600}


def test_training_request_has_environment_only_when_env_is_given():
    assert "Environment" not in training().request("job", "img", "role")
    assert training(env={"OMP_NUM_THREADS": "4"}).request("job", "img", "role")["Environment"] == {"OMP_NUM_THREADS": "4"}


def test_processing_request_passes_command_and_env_unchanged():
    spec = processing(program=["dbt", "build", "-t", "prod"], env={"MSG": "hi --privileged"})
    request = spec.request("job", "img", "role")
    assert request["AppSpecification"]["ContainerArguments"] == ["run", "dbt", "build", "-t", "prod"]
    assert request["Environment"] == {"MSG": "hi --privileged"}
    assert "ProcessingInputs" not in request and "ProcessingOutputConfig" not in request


def test_processing_input_and_output_use_the_same_folders_as_run_local():
    request = processing(input="s3://b/in", output="s3://b/out").request("job", "img", "role")
    assert request["ProcessingInputs"][0]["S3Input"]["LocalPath"] == "/opt/ml/processing/input"
    output = request["ProcessingOutputConfig"]["Outputs"][0]["S3Output"]
    assert output["LocalPath"] == "/opt/ml/processing/output"


def test_env_values_over_sagemakers_limit_are_rejected():
    with pytest.raises(ValueError, match="256"):
        processing(env={"A": "x" * 257})


def test_log_lines_are_labelled_with_the_host():
    assert Job.host_of("churn-20261104-153000-a1b2/algo-1-1730000000") == "algo-1"
