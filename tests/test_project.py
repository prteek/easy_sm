"""Project: one folder with its config. It knows where things are; asking changes nothing."""

from pathlib import Path

import pytest

from easy_sm.project import Project


@pytest.fixture
def project(tmp_path) -> Project:
    Project.create(tmp_path / "churn")
    return Project.open(tmp_path / "churn" / "easy_sm.toml")


def test_a_relative_folder_is_looked_up_from_the_project_not_the_current_folder(project, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert project.folder("data") == tmp_path / "churn" / "data"
    assert project.folder("/shared/data") == Path("/shared/data")


def test_asking_for_paths_creates_nothing(project):
    before = sorted(project.root.rglob("*"))
    _ = (project.src_dir, project.data_dir, project.output_dir, project.model_dir(), project.model_dir("lightgbm"))
    assert sorted(project.root.rglob("*")) == before


def test_project_for_a_model_changes_the_config_not_the_folder(project):
    toml = project.config.path
    toml.write_text(toml.read_text() + "\n[models.big]\ncount = 3\n")
    big = Project.open(toml).for_model("big")
    assert big.root == project.root
    assert big.config.get("train.count") == 3
    assert project.for_model(None) is project
