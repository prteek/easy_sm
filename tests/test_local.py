"""The docker commands easy_sm builds for local runs. No Docker needed."""

from dataclasses import fields
from pathlib import Path

import pytest
from typer.testing import CliRunner

from easy_sm.__main__ import app
from easy_sm.config import Config
from easy_sm.containers import Container, RunContainer, ServeContainer, TrainContainer
from easy_sm.endpoints import LocalEndpoint, PredictionTarget
from easy_sm.errors import InvalidValue, UsageError
from easy_sm.jobs import ProcessingSpec
from easy_sm.project import Project

DATA, MODEL, OUTPUT = Path("/p/data"), Path("/p/.easy_sm/model"), Path("/p/.easy_sm/output")


TAG = "churn:abc"


def train(**options) -> list[str]:
    return TrainContainer(tag=TAG, data_dir=DATA, model_dir=MODEL, output_dir=OUTPUT, **options).command()


def run(*command: str, **options) -> list[str]:
    return RunContainer(tag=TAG, data_dir=DATA, output_dir=OUTPUT, program=command, **options).command()


def serve(port: int = 8080, **options) -> list[str]:
    return ServeContainer(tag=TAG, model_dir=MODEL, port=port, **options).command()


def mounts(command: list[str]) -> list[str]:
    return [command[i + 1] for i, arg in enumerate(command) if arg == "-v"]


# --- train ---


def test_train_mounts_folders_where_sagemaker_puts_them():
    command = train()
    assert mounts(command) == [
        "/p/data:/opt/ml/input/data/training:ro",  # read-only: training can't change your data
        "/p/.easy_sm/model:/opt/ml/model",
        "/p/.easy_sm/output:/opt/ml/output",
    ]
    assert command[-2:] == ["churn:abc", "train"]
    assert "linux/amd64" in command


def test_train_env_goes_to_the_container_as_one_argument_each():
    command = train(env={"OMP_NUM_THREADS": "4"})
    i = command.index("OMP_NUM_THREADS=4")
    assert command[i - 1] == "-e" and command[-2:] == ["churn:abc", "train"]


# --- run ---


def test_run_passes_the_command_after_the_image():
    command = run("clean.py", "--date", "2026-11-01")
    assert command[-5:] == ["churn:abc", "run", "clean.py", "--date", "2026-11-01"]


def test_env_value_stays_one_argument_even_if_it_looks_like_a_flag():
    command = run("x.py", env={"MSG": "hi --privileged"})
    i = command.index("MSG=hi --privileged")
    assert command[i - 1] == "-e"
    assert "--privileged" not in command  # never a separate docker flag


def test_parse_env_keeps_equals_signs_and_empty_values():
    assert ProcessingSpec.parse_env(["A=1", "KEY=sk-12=34", "EMPTY="]) == {"A": "1", "KEY": "sk-12=34", "EMPTY": ""}


@pytest.mark.parametrize("bad", ["NOVALUE", "=x"])
def test_parse_env_rejects_pairs_without_a_key_or_equals(bad):
    with pytest.raises(ValueError):
        ProcessingSpec.parse_env([bad])


def test_missing_script_is_caught_before_starting_a_container(tmp_path):
    (tmp_path / "src").mkdir()
    project = Project(tmp_path, Config(tmp_path / "easy_sm.toml", {}))
    with pytest.raises(InvalidValue, match="clen.py"):
        project.check_script(["clen.py"])
    project.check_script(["make", "features"])  # not a .py file: nothing to check


# --- serve and invoke ---


def test_serve_is_reachable_from_this_machine_only():
    command = serve(8765)
    assert command[command.index("-p") + 1] == "127.0.0.1:8765:8080"
    assert "/p/.easy_sm/model:/opt/ml/model:ro" in mounts(command)


def test_serve_env_goes_to_the_container():
    command = serve(env={"SAGEMAKER_MODEL_SERVER_WORKERS": "1"})
    assert command[command.index("SAGEMAKER_MODEL_SERVER_WORKERS=1") - 1] == "-e"


def test_request_body_from_text_or_file(tmp_path):
    (tmp_path / "x.json").write_text('{"inputs": [[1]]}')
    assert PredictionTarget.read_body('{"a": 1}') == b'{"a": 1}'
    assert PredictionTarget.read_body(f"@{tmp_path / 'x.json'}") == b'{"inputs": [[1]]}'


def test_a_local_endpoint_has_no_variants_to_choose_from():
    with pytest.raises(UsageError, match="--variant applies to SageMaker endpoints only"):
        LocalEndpoint(8080).invoke(b"{}", "application/json", variant="control")


# --- local folder and CLI ---


def test_local_folder_ignores_itself_in_git(tmp_path):
    project = Project(tmp_path, Config(tmp_path / "easy_sm.toml", {}))
    project.make_local_dirs()
    assert project.model_dir().is_dir() and project.output_dir.is_dir()
    assert (tmp_path / ".easy_sm" / ".gitignore").read_text() == "*\n"


def test_cloud_only_options_are_rejected_with_local(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    CliRunner().invoke(app, ["init", "--name", "churn"])
    result = CliRunner().invoke(app, ["train", "--local", "--instance", "ml.m5.large"])
    assert result.exit_code == 2
    assert "only apply to SageMaker jobs" in result.stderr


# --- AWS credentials for local containers ---


def any_container(kind: type[Container]) -> Container:
    """One of each kind, including kinds added later: unknown fields fail here."""
    values = {"tag": TAG, "data_dir": DATA, "model_dir": MODEL, "output_dir": OUTPUT, "program": ("x.py",), "port": 8080,
              "env": {}, "credentials": {"AWS_SECRET_ACCESS_KEY": "s3cret"}}  # fmt: skip
    return kind(**{f.name: values[f.name] for f in fields(kind)})


@pytest.mark.parametrize("kind", Container.__subclasses__())
def test_every_container_gets_credentials_by_name_never_by_value(kind):
    container = any_container(kind)
    command = container.command()
    assert command[command.index("AWS_SECRET_ACCESS_KEY") - 1] == "-e"  # docker copies the value from its own env
    assert not any("s3cret" in arg for arg in command)
    assert "s3cret" not in repr(container)  # so a traceback or log can't show it either


@pytest.mark.parametrize("kind", Container.__subclasses__())
def test_no_container_mounts_the_aws_folder(kind):
    assert not any(".aws" in mount for mount in mounts(any_container(kind).command()))


def test_dry_run_shows_credential_names_but_not_values(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    CliRunner().invoke(app, ["init", "--name", "churn"])
    (tmp_path / "uv.lock").write_text("version = 1\n")
    (tmp_path / "src" / "x.py").write_text("print('hi')\n")
    fake = {"AWS_ACCESS_KEY_ID": "AKIAFAKEFAKEFAKE", "AWS_SECRET_ACCESS_KEY": "fake-secret-value",
            "AWS_SESSION_TOKEN": None, "AWS_PROFILE": None, "AWS_REGION": "eu-west-1"}  # fmt: skip
    result = CliRunner().invoke(app, ["run", "--local", "--dry-run", "x.py"], env=fake)
    assert "AWS_SECRET_ACCESS_KEY" in result.stdout
    assert "fake-secret-value" not in result.stdout and "AKIAFAKEFAKEFAKE" not in result.stdout
