"""Named models: [models.NAME] tables, --model on train/serve/deploy, and lineage tags."""

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import boto3
import pytest
from typer.testing import CliRunner

from easy_sm.__main__ import app
from easy_sm.aws import Aws
from easy_sm.config import MODEL_ENV, Config, ModelSpec
from easy_sm.errors import ConfigError
from easy_sm.jobs import JobRepository, TrainingJob, TrainingSpec
from easy_sm.project import Project

runner = CliRunner()
NO_ENV: dict[str, str] = {}
T0 = datetime(2026, 12, 10, 12, 0, 0, tzinfo=UTC)


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "easy_sm.toml"
    path.write_text(text)
    return path


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner.invoke(app, ["init", "--name", "churn"])
    (tmp_path / "uv.lock").write_text("version = 1\n")  # stands in for `uv lock`
    toml = tmp_path / "easy_sm.toml"
    toml.write_text(toml.read_text() + '\n[models.lightgbm]\nenv = { NUM_LEAVES = "31" }\n')
    return tmp_path


# --- the [models.NAME] tables ---


def test_models_table_is_read_into_one_entry_per_model(tmp_path):
    cfg = Config.load(write(tmp_path, 'app_name = "churn"\n[models.baseline]\n[models.lightgbm]\ncount = 2\n'))
    assert cfg.models == {"baseline": ModelSpec("baseline"), "lightgbm": ModelSpec("lightgbm", count=2)}
    assert "models" not in cfg.values  # models are not ordinary settings


def test_unknown_setting_inside_a_model_is_rejected(tmp_path):
    with pytest.raises(ConfigError, match="unknown setting 'models.lightgbm.timeout'"):
        Config.load(write(tmp_path, 'app_name = "churn"\n[models.lightgbm]\ntimeout = "2h"\n'))


def test_wrong_type_inside_a_model_is_rejected(tmp_path):
    with pytest.raises(ConfigError, match="'models.lightgbm.count' should be int, got str"):
        Config.load(write(tmp_path, 'app_name = "churn"\n[models.lightgbm]\ncount = "2"\n'))


@pytest.mark.parametrize("name", ["baseline", "neural_net", "lightgbm-v2", "m2"])
def test_valid_model_names(tmp_path, name):
    Config.load(write(tmp_path, f'app_name = "churn"\n[models.{name}]\n'))


@pytest.mark.parametrize("name", ["LightGBM", "_net", "net_", "a__b", '"a b"', "a" * 33])
def test_model_names_must_be_lowercase_letters_digits_hyphens_or_underscores(tmp_path, name):
    with pytest.raises(ConfigError, match="model name"):
        Config.load(write(tmp_path, f'app_name = "churn"\n[models.{name}]\n'))


def test_model_env_values_must_be_strings(tmp_path):
    with pytest.raises(ConfigError, match="models.lightgbm.env values must be strings"):
        Config.load(write(tmp_path, 'app_name = "churn"\n[models.lightgbm]\nenv = { NUM_LEAVES = 31 }\n'))


@pytest.mark.parametrize("section", ["[train]", "[models.lightgbm]"])
def test_setting_easy_sm_model_yourself_is_rejected(tmp_path, section):
    with pytest.raises(ConfigError, match=MODEL_ENV):
        Config.load(write(tmp_path, f'app_name = "churn"\n{section}\nenv = {{ {MODEL_ENV} = "x" }}\n'))


# --- Config.for_model: the model's values folded into [train] ---


def test_model_env_is_merged_over_train_env():
    cfg = Config(
        Path("easy_sm.toml"),
        {"app_name": "churn", "train.env": {"OMP_NUM_THREADS": "4", "LOG_LEVEL": "info"}},
        {"lightgbm": ModelSpec("lightgbm", env={"LOG_LEVEL": "debug"})},
    )
    assert cfg.for_model("lightgbm").get("train.env") == {
        "OMP_NUM_THREADS": "4", "LOG_LEVEL": "debug", MODEL_ENV: "lightgbm",
    }  # fmt: skip


def test_model_sets_easy_sm_model_in_the_training_env_even_with_no_env_of_its_own():
    cfg = Config(Path("easy_sm.toml"), {"app_name": "churn"}, {"baseline": ModelSpec("baseline")})
    assert cfg.for_model("baseline").get("train.env") == {MODEL_ENV: "baseline"}


def test_model_instance_and_count_replace_the_train_values():
    cfg = Config(
        Path("easy_sm.toml"),
        {"app_name": "churn", "train.instance": "ml.m5.large", "train.count": 1},
        {"lightgbm": ModelSpec("lightgbm", instance="ml.m5.2xlarge", count=2)},
    )
    model = cfg.for_model("lightgbm")
    assert model.resolve("train.instance", env=NO_ENV)[0] == "ml.m5.2xlarge"
    assert model.resolve("train.count", env=NO_ENV)[0] == 2


def test_model_without_instance_keeps_the_train_instance():
    cfg = Config(Path("easy_sm.toml"), {"app_name": "churn", "train.instance": "ml.c5.xlarge"}, {"baseline": ModelSpec("baseline")})
    assert cfg.for_model("baseline").resolve("train.instance", env=NO_ENV)[0] == "ml.c5.xlarge"


def test_flag_still_beats_the_model_table():
    cfg = Config(Path("easy_sm.toml"), {"app_name": "churn"}, {"lightgbm": ModelSpec("lightgbm", instance="ml.m5.2xlarge")})
    assert cfg.for_model("lightgbm").resolve("train.instance", flag="ml.p3.2xlarge", env=NO_ENV) == (
        "ml.p3.2xlarge", "flag",
    )  # fmt: skip


def test_unknown_model_name_lists_the_models_that_exist():
    cfg = Config(Path("easy_sm.toml"), {"app_name": "churn"}, {"baseline": ModelSpec("baseline"), "lightgbm": ModelSpec("lightgbm")})
    with pytest.raises(ConfigError, match="No model 'xgboost'.*baseline, lightgbm"):
        cfg.for_model("xgboost")


def test_unknown_model_name_when_there_are_no_models_says_how_to_add_one():
    cfg = Config(Path("easy_sm.toml"), {"app_name": "churn"})
    with pytest.raises(ConfigError, match=r"\[models.xgboost\]"):
        cfg.for_model("xgboost")


# --- lineage: SageMaker tags on training jobs ---


def test_training_request_has_tags_only_when_given():
    spec = {"instance": "ml.m5.large", "count": 1, "input": "s3://b/in", "output": "s3://b/out", "timeout": 3600}
    assert "Tags" not in TrainingSpec(**spec).request("job", "img", "role")
    assert TrainingSpec(**spec, tags={"easy_sm:model": "lightgbm"}).request("job", "img", "role")["Tags"] == [
        {"Key": "easy_sm:model", "Value": "lightgbm"}
    ]


def test_tags_record_model_name_and_git_commit():
    assert TrainingSpec.lineage_tags("lightgbm", "abc123") == {"easy_sm:model": "lightgbm", "easy_sm:git-commit": "abc123"}


def test_tags_leave_out_what_is_not_known():
    assert TrainingSpec.lineage_tags(None, "abc123") == {"easy_sm:git-commit": "abc123"}
    assert TrainingSpec.lineage_tags(None, None) == {}


def git(folder: Path, *args: str) -> str:
    command = ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args]
    return subprocess.run(command, cwd=folder, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    git(tmp_path, "init", "-q")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "train.py").write_text("x = 1\n")
    (tmp_path / "easy_sm.toml").write_text('app_name = "churn"\n')
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-q", "-m", "first")
    return tmp_path


def commit(folder: Path, config_file: str = "easy_sm.toml") -> str | None:
    return Project(folder, Config(folder / config_file, {})).git_commit()


def test_git_commit_is_the_head_sha_of_the_project(repo):
    assert commit(repo) == git(repo, "rev-parse", "HEAD")


def test_git_commit_ends_with_dirty_when_files_are_uncommitted(repo):
    (repo / "src" / "train.py").write_text("x = 2\n")
    assert commit(repo) == git(repo, "rev-parse", "HEAD") + "-dirty"


def test_untracked_files_in_src_also_make_it_dirty(repo):
    (repo / "src" / "new_model.py").write_text("y = 1\n")
    assert commit(repo).endswith("-dirty")


def test_a_changed_config_file_makes_it_dirty(repo):
    (repo / "easy_sm.toml").write_text('app_name = "churn"\n[train]\ncount = 2\n')
    assert commit(repo).endswith("-dirty")


def test_the_config_file_chosen_with_config_counts_too(repo):
    (repo / "prod.toml").write_text('app_name = "churn"\n')
    assert not commit(repo).endswith("-dirty")
    assert commit(repo, "prod.toml").endswith("-dirty")


def test_files_training_does_not_use_leave_it_clean(repo):
    (repo / "train.log").write_text("log\n")
    (repo / "notes").mkdir()
    (repo / "notes" / "ideas.md").write_text("try lightgbm\n")
    assert commit(repo) == git(repo, "rev-parse", "HEAD")


def test_git_commit_is_none_outside_a_git_repo(tmp_path):
    assert commit(tmp_path) is None


# --- jobs inspect shows the tags ---


def training_job():
    aws = Aws(boto3.Session(region_name="eu-west-1"), account="123")
    return TrainingJob(aws, "j", {
        "TrainingJobName": "j", "TrainingJobStatus": "Completed", "CreationTime": T0, "TrainingEndTime": T0,
        "ResourceConfig": {"InstanceType": "ml.m5.large", "InstanceCount": 1},
        "AlgorithmSpecification": {"TrainingImage": "img"},
        "InputDataConfig": [{"DataSource": {"S3DataSource": {"S3Uri": "s3://b/in"}}}],
    })  # fmt: skip


def test_inspect_shows_model_name_and_commit_from_tags():
    tags = {"easy_sm:model": "lightgbm", "easy_sm:git-commit": "abc123-dirty"}
    lines = dict(training_job().inspect_lines(T0, tags))
    assert lines["model name"] == "lightgbm"
    assert lines["commit"] == "abc123-dirty"


def test_inspect_shows_dash_when_a_job_has_no_easy_sm_tags():
    lines = dict(training_job().inspect_lines(T0))
    assert lines["model name"] == "-"
    assert lines["commit"] == "-"


# --- local folders: one per model ---


def test_local_model_folder_is_per_model_with_model_option(tmp_path):
    project = Project(tmp_path, Config(tmp_path / "easy_sm.toml", {}))
    assert project.model_dir("lightgbm") == (tmp_path / ".easy_sm" / "models" / "lightgbm").resolve()
    assert project.output_dir == (tmp_path / ".easy_sm" / "output").resolve()


def test_local_model_folder_is_unchanged_without_model_option(tmp_path):
    project = Project(tmp_path, Config(tmp_path / "easy_sm.toml", {}))
    assert project.model_dir() == (tmp_path / ".easy_sm" / "model").resolve()


def test_train_local_with_model_mounts_its_folder_and_tells_the_container(project):
    result = runner.invoke(app, ["train", "--local", "--dry-run", "--model", "lightgbm"])
    assert result.exit_code == 0, result.output
    docker = json.loads(result.stdout)["docker"]
    assert f"{(project / '.easy_sm' / 'models' / 'lightgbm').resolve()}:/opt/ml/model" in docker
    assert f"{MODEL_ENV}=lightgbm" in docker
    assert "NUM_LEAVES=31" in docker


def test_train_with_an_unknown_model_fails_before_doing_anything(project):
    result = runner.invoke(app, ["train", "--local", "--dry-run", "--model", "xgboost"])
    assert result.exit_code == 1
    assert "No model 'xgboost'" in result.stderr


def test_serve_local_with_model_fails_when_that_model_was_never_trained(project):
    result = runner.invoke(app, ["endpoints", "serve", "--local", "--model", "lightgbm"])
    assert result.exit_code == 1
    assert "easy_sm train --local --model lightgbm" in result.stderr


# --- deploy: --model NAME is the newest job of that model; --tarball is an S3 file ---


def test_latest_model_search_filters_on_model_tag_and_completed():
    request = JobRepository.search_request("lightgbm")
    filters = {f["Name"]: (f["Operator"], f["Value"]) for f in request["SearchExpression"]["Filters"]}
    assert request["Resource"] == "TrainingJob"
    assert filters["Tags.easy_sm:model"] == ("Equals", "lightgbm")
    assert filters["TrainingJobStatus"] == ("Equals", "Completed")
    assert (request["SortBy"], request["SortOrder"]) == ("CreationTime", "Descending")


def test_deploy_model_given_an_s3_path_points_to_tarball(project):
    result = runner.invoke(
        app, ["endpoints", "deploy", "--model", "s3://b/model.tar.gz"], env={"SAGEMAKER_ROLE": "arn:aws:iam::1:role/r"}
    )
    assert result.exit_code == 1
    assert "--tarball" in result.stderr
