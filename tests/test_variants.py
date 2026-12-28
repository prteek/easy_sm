"""Several models behind one endpoint: [endpoint.variants.NAME], deploy --variants, traffic, rollback,
invoke --variant and describe."""

from dataclasses import FrozenInstanceError
from datetime import UTC, datetime
from pathlib import Path

import boto3
import pytest
from typer.testing import CliRunner

from easy_sm.__main__ import app
from easy_sm.aws import Aws, ResourceName
from easy_sm.config import Config, VariantSpec
from easy_sm.deployment import (
    Deployment,
    InstanceHosting,
    LatestJob,
    LatestModelJob,
    ModelSource,
    NamedJob,
    ResolvedModel,
    Tarball,
    Variant,
    VariantsDeployment,
)  # fmt: skip
from easy_sm.endpoints import Endpoint, EndpointDetails
from easy_sm.errors import CloudError, ConfigError

runner = CliRunner()
WHEN = datetime(2026, 12, 10, 15, 30, 0, tzinfo=UTC)
HASH = "a1b2c3d4e5f6"
ROLE = {"SAGEMAKER_ROLE": "arn:aws:iam::1:role/r"}
AWS = Aws(boto3.Session(region_name="eu-west-1"), account="123")  # never called here
MODELS = '[models.baseline]\n[models.lightgbm]\n'


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "easy_sm.toml"
    path.write_text(f'app_name = "churn"\n{text}')
    return path


def model(data: str = "s3://b/model.tar.gz", image: str = f"acct.dkr.ecr/churn:{HASH}") -> ResolvedModel:
    return ResolvedModel(data=data, image_uri=image, source={})


def several(*variants: Variant) -> Deployment:
    return VariantsDeployment(endpoint="churn", role="role", env={}, when=WHEN, variants=variants)


def variant(name: str, weight: float, count: int = 1) -> Variant:
    return Variant(name, model(), InstanceHosting("ml.m5.large", count), weight)


# --- [endpoint.variants.NAME] in easy_sm.toml ---


def test_variants_are_read_from_endpoint_variants_tables(tmp_path):
    cfg = Config.load(write(tmp_path, MODELS + '[endpoint]\ninstance = "ml.m5.large"\n'
                     '[endpoint.variants.control]\nmodel = "baseline"\nweight = 80\n'
                     '[endpoint.variants.treatment]\njob = "churn-20261210-120000-a1b2c3d4e5f6"\n'
                     'weight = 20\ninstance = "ml.c5.large"\ncount = 2\n'))  # fmt: skip
    assert cfg.variants == {
        "control": VariantSpec("control", model="baseline", weight=80),
        "treatment": VariantSpec("treatment", job="churn-20261210-120000-a1b2c3d4e5f6", weight=20,
                                 instance="ml.c5.large", count=2),
    }  # fmt: skip
    assert cfg.get("endpoint.instance") == "ml.m5.large"  # the rest of [endpoint] is read as before


@pytest.mark.parametrize("source", ["", 'model = "baseline"\njob = "j"\n'])
def test_variant_needs_exactly_one_of_model_or_job(tmp_path, source):
    with pytest.raises(ConfigError, match="exactly one of model or job"):
        Config.load(write(tmp_path, MODELS + f"[endpoint.variants.control]\n{source}"))


def test_variant_model_must_be_a_models_table(tmp_path):
    with pytest.raises(ConfigError, match=r"No model 'xgboost'.*baseline, lightgbm"):
        Config.load(write(tmp_path, MODELS + '[endpoint.variants.control]\nmodel = "xgboost"\n'))


@pytest.mark.parametrize("name", ["control", "Treatment-2", "a" * 63])
def test_valid_variant_names(tmp_path, name):
    Config.load(write(tmp_path, MODELS + f'[endpoint.variants.{name}]\nmodel = "baseline"\n'))


@pytest.mark.parametrize("name", ["neural_net", "-control", "control-", "a" * 64])
def test_variant_names_follow_sagemakers_rule(tmp_path, name):
    with pytest.raises(ConfigError, match="variant name"):
        Config.load(write(tmp_path, MODELS + f'[endpoint.variants.{name}]\nmodel = "baseline"\n'))


def test_unknown_setting_in_a_variant_is_rejected(tmp_path):
    with pytest.raises(ConfigError, match="unknown setting 'endpoint.variants.control.serverless'"):
        Config.load(write(tmp_path, MODELS + '[endpoint.variants.control]\nmodel = "baseline"\nserverless = true\n'))


@pytest.mark.parametrize("weight", ["-1", "true", '"50"'])
def test_variant_weight_must_be_a_number_not_below_zero(tmp_path, weight):
    with pytest.raises(ConfigError, match="endpoint.variants.control.weight"):
        Config.load(write(tmp_path, MODELS + f'[endpoint.variants.control]\nmodel = "baseline"\nweight = {weight}\n'))


def test_variant_weight_and_count_default_to_1_and_instance_is_left_to_the_endpoint(tmp_path):
    cfg = Config.load(write(tmp_path, MODELS + '[endpoint.variants.control]\nmodel = "baseline"\n'))
    control = cfg.variants["control"]
    assert (control.model, control.job, control.weight, control.count, control.instance) == ("baseline", None, 1, 1, None)


def test_a_loaded_variant_or_model_cannot_be_changed(tmp_path):
    cfg = Config.load(write(tmp_path, MODELS + '[endpoint.variants.control]\nmodel = "baseline"\n'))
    with pytest.raises(FrozenInstanceError):
        cfg.variants["control"].weight = 50
    with pytest.raises(FrozenInstanceError):
        cfg.models["baseline"].count = 2


# --- the endpoint config request ---


def test_variants_config_has_one_production_variant_each_with_its_weight():
    request = several(variant("control", 80), variant("treatment", 20, count=2)).config_request()
    m1, m2 = (str(ResourceName.for_variant("churn", name, HASH, WHEN)) for name in ("control", "treatment"))
    assert request["EndpointConfigName"] == str(ResourceName("churn", HASH, WHEN))
    assert request["ProductionVariants"] == [
        {"VariantName": "control", "ModelName": m1, "InstanceType": "ml.m5.large", "InitialInstanceCount": 1,
         "InitialVariantWeight": 80.0},
        {"VariantName": "treatment", "ModelName": m2, "InstanceType": "ml.m5.large", "InitialInstanceCount": 2,
         "InitialVariantWeight": 20.0},
    ]  # fmt: skip


def test_each_variant_gets_its_own_model_name_that_fits_63_characters():
    control = str(ResourceName.for_variant("a" * 63, "control", HASH, WHEN))
    treatment = str(ResourceName.for_variant("a" * 63, "treatment", HASH, WHEN))
    assert control != treatment
    assert len(control) <= 63 and len(treatment) <= 63


def test_variants_config_rejects_weights_that_sum_to_zero():
    with pytest.raises(ValueError, match="weight"):
        several(variant("control", 0), variant("treatment", 0))


def test_more_than_10_variants_is_rejected():
    with pytest.raises(ValueError, match="10"):
        several(*(variant(f"v{i}", 1) for i in range(11)))


def test_new_config_records_the_config_it_replaces():
    request = Endpoint.with_previous_config({"EndpointConfigName": "new"}, "old")
    assert request["Tags"] == [{"Key": "easy_sm:previous-config", "Value": "old"}]


def test_first_deploy_records_no_previous_config():
    assert "Tags" not in Endpoint.with_previous_config({"EndpointConfigName": "new"}, None)


# --- rollback, traffic and invoke ---


def test_rollback_target_is_the_recorded_previous_config():
    assert Endpoint(AWS, "churn").rollback_target({"easy_sm:previous-config": "old", "other": "x"}) == "old"


def test_rollback_without_a_recorded_config_fails_with_a_hint():
    with pytest.raises(CloudError, match="no earlier config recorded"):
        Endpoint(AWS, "churn").rollback_target({})


CURRENT = {"control": 80.0, "treatment": 20.0}


def test_traffic_request_sets_only_the_named_variants():
    assert Endpoint(AWS, "churn").traffic_request(CURRENT, {"treatment": 50}) == {
        "EndpointName": "churn",
        "DesiredWeightsAndCapacities": [{"VariantName": "treatment", "DesiredWeight": 50.0}],
    }


def test_traffic_rejects_unknown_variants_listing_the_ones_there():
    with pytest.raises(ValueError, match="No variant 'treatmnet'.*control, treatment"):
        Endpoint(AWS, "churn").traffic_request(CURRENT, {"treatmnet": 50})


def test_traffic_rejects_negative_weights():
    with pytest.raises(ValueError, match="must not be below 0"):
        Endpoint(AWS, "churn").traffic_request(CURRENT, {"control": -1})


def test_traffic_rejects_turning_all_traffic_off():
    with pytest.raises(ValueError, match="all variants"):
        Endpoint(AWS, "churn").traffic_request(CURRENT, {"control": 0, "treatment": 0})


def test_weights_parse_from_name_equals_number():
    assert Endpoint.parse_weights(["control=50", "treatment=12.5"]) == {"control": 50.0, "treatment": 12.5}
    for bad in (["control"], ["control=lots"], ["=5"]):
        with pytest.raises(ValueError, match="NAME=NUMBER"):
            Endpoint.parse_weights(bad)


def test_invoke_targets_a_variant_only_when_given():
    assert "TargetVariant" not in Endpoint(AWS, "churn").invoke_request(b"{}", "application/json")
    assert Endpoint(AWS, "churn").invoke_request(b"{}", "application/json", "treatment")["TargetVariant"] == "treatment"


# --- endpoints describe ---


def two_variant_details():
    return {
        "endpoint": {"EndpointName": "churn", "EndpointStatus": "InService", "EndpointConfigName": "c",
                     "LastModifiedTime": WHEN,
                     "ProductionVariants": [{"VariantName": "control", "CurrentWeight": 3.0},
                                            {"VariantName": "treatment", "CurrentWeight": 1.0}]},
        "variants": [
            {"variant": {"VariantName": "control", "InstanceType": "ml.m5.large", "InitialInstanceCount": 1},
             "model": {"PrimaryContainer": {"Image": "img:aaa", "ModelDataUrl": "s3://m/control"}}},
            {"variant": {"VariantName": "treatment", "InstanceType": "ml.c5.large", "InitialInstanceCount": 2},
             "model": {"PrimaryContainer": {"Image": "img:bbb", "ModelDataUrl": "s3://m/treatment",
                                            "Environment": {"TOKEN": "x"}}}},
        ],
    }  # fmt: skip


def test_describe_lists_every_variant_with_its_share_of_traffic():
    assert dict(EndpointDetails(**two_variant_details()).lines())["variants"] == "control 75%, treatment 25%"


def test_describe_shows_each_variants_size_model_data_image_and_env():
    lines = dict(EndpointDetails(**two_variant_details()).lines())
    assert lines["control size"] == "ml.m5.large × 1"
    assert lines["treatment size"] == "ml.c5.large × 2"
    assert lines["control model data"] == "s3://m/control"
    assert lines["treatment image"] == "img:bbb"
    assert lines["treatment env"] == "TOKEN"
    assert "size" not in lines  # the single-variant labels are not mixed in


# --- where a deployed model comes from ---

NO_SOURCE = {"latest": False, "model": None, "job": None, "tarball": None, "variants": False}


@pytest.mark.parametrize(
    ("option", "source"),
    [
        ({"latest": True}, LatestJob()),
        ({"model": "lightgbm"}, LatestModelJob("lightgbm")),
        ({"job": "churn-1"}, NamedJob("churn-1")),
        ({"tarball": "s3://b/model.tar.gz"}, Tarball("s3://b/model.tar.gz")),
        ({"variants": True}, None),  # each variant has a source of its own
    ],
)
def test_each_deploy_option_is_its_own_source(option, source):
    assert ModelSource.from_options(**{**NO_SOURCE, **option}) == source


def test_a_variants_source_is_its_job_or_its_models_newest_job():
    assert ModelSource.of_variant(VariantSpec("control", model="baseline")) == LatestModelJob("baseline")
    assert ModelSource.of_variant(VariantSpec("control", job="churn-1")) == NamedJob("churn-1")


# --- the CLI ---


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner.invoke(app, ["init", "--name", "churn"])
    return tmp_path


def add(project: Path, text: str) -> None:
    toml = project / "easy_sm.toml"
    toml.write_text(toml.read_text() + "\n" + text)


@pytest.mark.parametrize(
    "sources",
    [
        ["--latest", "--job", "x"],
        ["--latest", "--model", "lightgbm"],
        ["--job", "x", "--tarball", "s3://b/model.tar.gz"],
        ["--variants", "--latest"],
        [],
    ],
)
def test_deploy_needs_exactly_one_source(sources):
    result = runner.invoke(app, ["endpoints", "deploy", *sources])
    assert result.exit_code == 2
    assert "exactly one of --latest, --model NAME, --job JOB, --tarball S3 or --variants" in result.stderr


def test_deploy_variants_without_variant_tables_says_how_to_add_them(project):
    result = runner.invoke(app, ["endpoints", "deploy", "--variants"], env=ROLE)
    assert result.exit_code == 1
    assert "[endpoint.variants." in result.stderr


def test_deploy_variants_is_refused_for_serverless(project):
    toml = project / "easy_sm.toml"
    toml.write_text(toml.read_text().replace("# serverless = true", "serverless = true"))
    add(project, MODELS + '[endpoint.variants.control]\nmodel = "baseline"\n')
    result = runner.invoke(app, ["endpoints", "deploy", "--variants"], env=ROLE)
    assert result.exit_code == 1
    assert "serverless" in result.stderr


def test_invoke_variant_with_local_is_rejected(project):
    result = runner.invoke(app, ["endpoints", "invoke", "--local", "--variant", "control", "-d", "{}"])
    assert result.exit_code == 2
    assert "--variant" in result.stderr
