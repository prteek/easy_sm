"""The AWS account, S3 paths and resource names, without calling AWS."""

from datetime import UTC, datetime

import boto3
import pytest

from easy_sm.aws import Aws, ResourceName, S3Path
from easy_sm.errors import CloudError

WHEN = datetime(2026, 11, 4, 15, 30, 0, tzinfo=UTC)
HASH = "a1b2c3d4e5f6"


# --- Aws ---


def test_credentials_are_left_to_boto3_like_the_aws_cli():
    assert Aws.session_options("eu-west-1") == {"region_name": "eu-west-1"}  # no profile, no keys
    assert Aws.session_options(None) == {}  # no region either: boto3 uses AWS_DEFAULT_REGION / ~/.aws


def test_no_region_anywhere_says_how_to_set_one(monkeypatch):
    for name in ("AWS_REGION", "AWS_DEFAULT_REGION", "AWS_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", "/dev/null")
    with pytest.raises(CloudError, match=r"No AWS region: set \[aws\] region in easy_sm.toml or AWS_REGION"):
        Aws.connect(None)


def test_default_bucket_is_the_one_sagemaker_uses():
    aws = Aws(boto3.Session(region_name="eu-west-1"), account="123")
    assert aws.default_bucket == "sagemaker-eu-west-1-123"


def test_credential_env_for_temporary_credentials():
    env = Aws.credential_env("AKIA", "secret", "token", "eu-west-1")
    assert env == {"AWS_ACCESS_KEY_ID": "AKIA", "AWS_SECRET_ACCESS_KEY": "secret", "AWS_SESSION_TOKEN": "token",
                   "AWS_REGION": "eu-west-1", "AWS_DEFAULT_REGION": "eu-west-1"}  # fmt: skip


def test_credential_env_without_token_or_region():
    env = Aws.credential_env("AKIA", "secret", None, None)
    assert env == {"AWS_ACCESS_KEY_ID": "AKIA", "AWS_SECRET_ACCESS_KEY": "secret"}


# --- S3Path ---


def test_s3_path_has_a_bucket_and_a_key():
    path = S3Path("s3://bucket/churn/data")
    assert (path.bucket, path.key) == ("bucket", "churn/data")


def test_anything_but_an_s3_path_is_rejected_when_created():
    with pytest.raises(CloudError, match="'/local/data' is not an S3 path"):
        S3Path("/local/data")


def test_upload_plan_skips_hidden_files_and_keeps_folders(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "train.csv").write_text("x")
    (tmp_path / "sub" / "extra.csv").write_text("y")
    (tmp_path / ".DS_Store").write_text("z")
    plan = S3Path("s3://bucket/churn/data/").upload_plan(tmp_path)
    assert [key for _, key in plan] == ["churn/data/sub/extra.csv", "churn/data/train.csv"]


# --- ResourceName ---


def test_job_name_is_sortable_and_ends_with_the_image_hash():
    assert str(ResourceName.for_job(f"churn:{HASH}", WHEN)) == "churn-20261104-153000-a1b2c3d4e5f6"


def test_longest_app_name_still_fits_sagemakers_63_characters():
    assert str(ResourceName.for_job("a" * 32 + f":{HASH}", WHEN)).startswith("a" * 32 + "-2026")
    assert len(str(ResourceName.for_job("a" * 32 + f":{HASH}", WHEN))) <= 63


def test_each_deploy_gets_a_new_model_and_config_name():
    assert str(ResourceName("churn", HASH, WHEN)) == "churn-20261104-153000-a1b2c3d4e5f6"


def test_long_endpoint_names_are_shortened_to_fit_63_characters():
    name = str(ResourceName("e" * 63, HASH, WHEN))
    assert len(name) == 63 and name.endswith(HASH)


def test_latest_job_ignores_other_apps_with_a_similar_name():
    names = ["churn-v2-20261104-160000-ffffffffffff", "churn-20261104-150000-a1b2c3d4e5f6", "churn-old-manual"]
    assert ResourceName.first_of_app(names, "churn") == "churn-20261104-150000-a1b2c3d4e5f6"
    assert ResourceName.first_of_app(names[:1], "churn") is None
